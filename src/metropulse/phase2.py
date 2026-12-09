"""Phase 2 external data ablations (ADR-0014).

    metropulse --profile extended phase2 --stage fetch    # download + tidy tables (external.py)
    metropulse --profile extended phase2 --stage ablate   # 2025 selection folds, every group
    metropulse --profile extended phase2 --stage report

Base = the incumbent LightGBM recipe on the Phase 1 feature list. Each external group is added
alone, then all together; the weather oracle (observed weather at the target hour) is fitted
only as a ceiling. Development data stops at research.dev_end, as in Phase 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse import phase1
from metropulse.boosters import fit_model, predict
from metropulse.config import Settings
from metropulse.evaluation import compare, dev_folds
from metropulse.experiments import SMALL
from metropulse.external import GROUPS, ORACLE, UNAVAILABLE, add_external, ext_dir, load_tables
from metropulse.features import FEATURES
from metropulse.ops import log, run_metadata, write_json
from metropulse.research import _research, load_frames, segments_from

BASE = "base"
SLICES = ("all zones", "low-volume zones", "near holiday")


def work_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / "phase2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "phase2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def boroughs(settings: Settings) -> dict[int, str]:
    _, zones = load_frames(settings)
    return dict(zip(zones["LocationID"].astype(int), zones["Borough"].astype(str), strict=True))


def available_groups(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Groups whose source downloaded (calendar facts are computed, so always available)."""
    return [g for g in GROUPS if g in tables or g == "calendar_ext"]


def tables_fingerprint(settings: Settings) -> str:
    """Hash of every external table file: cached predictions are reused only for the same data."""
    h = hashlib.sha256()
    for p in sorted(ext_dir(settings).glob("*.parquet")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def check_sources(manifest: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    """Every pre-registered source must be present: a failed download may not silently shrink
    the Bonferroni family. A group is dropped only by an ADR amendment (listed in UNAVAILABLE)."""
    problems = {g: str(t["error"]) for g, t in manifest.get("tables", {}).items() if "error" in t}
    for g in GROUPS:
        if g != "calendar_ext" and g not in tables:
            problems.setdefault(g, "no table")
    if problems:
        raise RuntimeError(
            f"external sources missing or failed; fix or amend ADR-0014 first: {problems}"
        )


def arm_features(groups: list[str]) -> dict[str, list[str]]:
    arms = {BASE: list(FEATURES)}
    arms |= {g: [*FEATURES, *GROUPS[g]] for g in groups}
    arms["all_groups"] = [*FEATURES, *(c for g in groups for c in GROUPS[g])]
    arms["weather_oracle"] = [*FEATURES, *ORACLE]
    return arms


def _fold_predictions(
    settings: Settings, df: pd.DataFrame, arms: dict[str, list[str]], tag: str, data_hash: str
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fit every arm on every selection fold (cached per fold; a changed arm set refits)."""
    r = _research(settings)
    inc = phase1.incumbent_params(settings)
    preds, costs = [], []
    keep = ["fold", "zone", "horizon", "target_time", "target_date", "target", "segment",
            "near_holiday", "borough_name", *arms]  # fmt: skip
    for fold in dev_folds(r, "selection"):
        cache = work_dir(settings) / f"{tag}_{fold.name}.parquet"
        meta = cache.with_suffix(".json")
        key = {"arms": arms, "data": data_hash}
        if cache.exists() and json.loads(meta.read_text("utf-8")).get("key") == key:
            preds.append(pd.read_parquet(cache))
            costs += json.loads(meta.read_text("utf-8"))["costs"]
            continue
        m = fold.masks(df["target_date"])
        fit, valid = df[m["fit"]], df[m["valid"]]
        test = df[m["test"]].copy()
        seg = segments_from(df[m["train"]])
        test["segment"] = test["zone"].map(seg).fillna("under_1_per_h")
        test["fold"] = fold.name
        c: list[dict[str, Any]] = []
        for arm, feats in arms.items():
            mdl = fit_model(
                "lightgbm", inc, fit, valid, feats, r.max_boosting_rounds, settings.seed
            )
            test[arm] = predict(mdl, test)
            c.append(
                {
                    "fold": fold.name,
                    "arm": arm,
                    "fit_seconds": mdl.fit_seconds,
                    "rounds": mdl.rounds,
                }
            )
            log("phase2.fit", fold=fold.name, arm=arm, seconds=round(mdl.fit_seconds, 1))
        test[keep].to_parquet(cache)
        write_json(meta, {"key": key, "costs": c})
        preds.append(test[keep])
        costs += c
    return pd.concat(preds, ignore_index=True), costs


def _slices(pred: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"all zones": pred, "low-volume zones": pred[pred["segment"].isin(SMALL)],
            "near holiday": pred[pred["near_holiday"]]}  # fmt: skip


def _compare_arms(
    settings: Settings, pred: pd.DataFrame, arms: list[str], alpha: float
) -> pd.DataFrame:
    r = _research(settings)
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    rows = []
    for sname, part in _slices(pred).items():
        for arm in arms:
            if part.empty:  # e.g. no holiday inside the folds: recorded, treated as not worse
                rows.append({"slice": sname, "candidate": arm, "note": "no rows"})
                continue
            c: dict[str, Any] = compare(
                part, arm, BASE, r.bootstrap_block_days, reps, settings.seed, alpha
            )
            rows.append({"slice": sname, "candidate": arm, **c})
    return pd.DataFrame(rows)


def _accuracy(pred: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    acc = []
    for sname, part in _slices(pred).items():
        if part.empty:
            continue
        y = part["target"].to_numpy(float)
        for arm in arms:
            e = part[arm].to_numpy(float) - y
            acc.append({"slice": sname, "candidate": arm, "mae": float(np.abs(e).mean()),
                        "wape": float(np.abs(e).sum() / y.sum()), "bias": float(e.mean())})  # fmt: skip
    return pd.DataFrame(acc)


def _costs(costs: list[dict[str, Any]]) -> pd.DataFrame:
    c = pd.DataFrame(costs).rename(columns={"arm": "candidate"})
    return (
        c.groupby("candidate")
        .agg(fit_seconds=("fit_seconds", "sum"), rounds=("rounds", "median"))
        .reset_index()
    )


def coverage(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Share of rows where each external column is missing or non-zero."""
    rows = []
    for g in [*groups, "weather_oracle"]:
        for col in ORACLE if g == "weather_oracle" else GROUPS[g]:
            rows.append({"group": g, "column": col, "missing_share": float(df[col].isna().mean()),
                         "nonzero_share": float((df[col].fillna(0) != 0).mean())})  # fmt: skip
    return pd.DataFrame(rows)


Refit = Callable[[list[str]], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]


def decide_groups(
    comps: pd.DataFrame, acc: pd.DataFrame, cost: pd.DataFrame, groups: list[str], refit: Refit
) -> tuple[
    list[dict[str, Any]], list[str], dict[str, Any] | None, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """ADR-0014: each group against the base. If two or more pass, `refit(retained)` fits them
    together and returns (comparisons, accuracy, costs) for the arm "retained"; the set is adopted
    only if it passes too, else the single passing group with the lowest MAE."""
    decision, _ = phase1.decide_candidates(comps, cost, acc, candidates=groups, base=BASE)
    passing = sorted((d["mae"], d["candidate"]) for d in decision if d["passes"])
    if len(passing) < 2:
        return decision, [g for _, g in passing], None, comps, acc, cost
    retained = [g for _, g in passing]
    ccomp, cacc, ccost = refit(retained)
    cdec, cwin = phase1.decide_candidates(ccomp, ccost, cacc, candidates=["retained"], base=BASE)
    adopted = retained if cwin == "retained" else [passing[0][1]]
    comps = pd.concat([comps, ccomp], ignore_index=True)
    acc = pd.concat([acc, cacc[cacc["candidate"] == "retained"]], ignore_index=True)
    cost = pd.concat([cost, ccost[ccost["candidate"] == "retained"]], ignore_index=True)
    return decision, adopted, {"groups": retained, "decision": cdec[0]}, comps, acc, cost


def run_ablation(settings: Settings, geo: dict[str, Any]) -> dict[str, Any]:
    r = _research(settings)
    run_info = run_metadata(settings)
    tables = load_tables(settings)
    manifest = json.loads((ext_dir(settings) / "_manifest.json").read_text("utf-8"))
    check_sources(manifest, tables)
    data_hash = tables_fingerprint(settings)
    groups = available_groups(tables)
    df = phase1.dev_frame(settings, geo)
    first = min(f.train_start for f in dev_folds(r, "selection"))
    df = df[df["target_date"] >= first].reset_index(drop=True)  # only rows the folds use
    df = add_external(df, tables, boroughs(settings), [*groups, "weather_oracle"])
    out = out_dir(settings)
    test_rows = np.zeros(len(df), bool)
    for fold in dev_folds(r, "selection"):
        test_rows |= fold.masks(df["target_date"])["test"].to_numpy()
    coverage(df[test_rows], groups).to_csv(out / "coverage.csv", index=False)

    arms = arm_features(groups)
    pred, costs = _fold_predictions(settings, df, arms, "ablate", data_hash)
    alpha = 0.05 / len(groups)  # Bonferroni over the groups eligible for adoption (ADR-0014)
    comps = _compare_arms(settings, pred, [a for a in arms if a != BASE], alpha)
    acc = _accuracy(pred, list(arms))
    cost = _costs(costs)

    def refit(retained: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        cols = [c for g in retained for c in GROUPS[g]]
        both = {BASE: list(FEATURES), "retained": [*FEATURES, *cols]}
        cpred, ccost = _fold_predictions(settings, df, both, "retained", data_hash)
        return (
            _compare_arms(settings, cpred, ["retained"], alpha),
            _accuracy(cpred, list(both)),
            _costs(ccost),
        )

    decision, adopted, combined, comps, acc, cost = decide_groups(comps, acc, cost, groups, refit)
    comps.to_csv(out / "ablation_comparisons.csv", index=False)
    acc.to_csv(out / "ablation_accuracy.csv", index=False)
    cost.to_csv(out / "ablation_costs.csv", index=False)
    summary = {
        "rule": "ADR-0014: simultaneous all-zone interval vs base entirely below 1 (below 0.99 if fit "
        "time > 3x base); neither the low-volume nor the near-holiday interval entirely above 1",
        "family_size": len(groups), "groups_tested": groups, "unavailable": UNAVAILABLE,
        "decisions": decision, "combined": combined, "adopted": adopted,
        "adopted_columns": [c for g in adopted for c in GROUPS[g]],
        "sources": manifest["tables"], "external_data_sha256": data_hash, "run": run_info,
        "test_period_used": False,
    }  # fmt: skip
    write_json(out / "phase2_summary.json", summary)
    log("phase2.ablate", adopted=adopted)
    return summary


def adopted_groups(settings: Settings) -> list[str]:
    """External groups the holdout must add. Refuses until the Phase 2 decision exists."""
    path = out_dir(settings) / "phase2_summary.json"
    if not path.exists():
        raise RuntimeError(
            f"{path} missing: the holdout waits for the Phase 2 decision (ADR-0013 amendment 4)"
        )
    return list(json.loads(path.read_text("utf-8"))["adopted"])


def _ci(rows: pd.DataFrame) -> str:
    if rows.empty or pd.isna(rows.iloc[0].get("ratio")):
        return "no rows"
    x = rows.iloc[0]
    return f"{x['ratio']:.4f} [{x['fw_ci_low']:.4f}, {x['fw_ci_high']:.4f}]"


def write_report(settings: Settings) -> Path:
    out = out_dir(settings)
    s = json.loads((out / "phase2_summary.json").read_text("utf-8"))
    comps = pd.read_csv(out / "ablation_comparisons.csv")
    acc = pd.read_csv(out / "ablation_accuracy.csv")
    cost = pd.read_csv(out / "ablation_costs.csv").set_index("candidate")
    cov = pd.read_csv(out / "coverage.csv")
    base_fit = float(cost["fit_seconds"].astype(float)[BASE])
    dec = {d["candidate"]: d for d in s["decisions"]}
    lines = [f"# Phase 2 external data: profile `{settings.profile}`", "",
             "Protocol: docs/adr/0014-phase2-external-data-protocol.md. Development folds only "
             "(the selection origins); the unseen period is not used here.", "",
             f"Rule: {s['rule']}. Family size {s['family_size']} (Bonferroni).", "",
             "## Sources", "", "| Group | Rows | First available | Last available | Download MB |",
             "|---|---|---|---|---|"]  # fmt: skip
    for g, t in s["sources"].items():
        if "error" in t:
            lines.append(f"| {g} | download failed: {t['error']} | | | |")
        else:
            lines.append(
                f"| {g} | {t['rows']:,} | {t['first']} | {t['last']} | {t['bytes'] / 1e6:.1f} |"
            )
    lines += ["", "Not available: " + "; ".join(f"**{k}**: {v}" for k, v in s["unavailable"].items()) + ".", "",
              "## Ablation (MAE ratio vs base, simultaneous interval)", "",
              "| Arm | All zones | Low-volume zones | Near holiday | MAE | Fit time vs base | Rule |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm in comps["candidate"].unique():
        cell = {
            sl: _ci(comps[(comps["candidate"] == arm) & (comps["slice"] == sl)]) for sl in SLICES
        }
        mae = acc[(acc["candidate"] == arm) & (acc["slice"] == "all zones")]["mae"]
        ratio = (
            float(cost.loc[arm, "fit_seconds"]) / base_fit if arm in cost.index else float("nan")
        )
        verdict = "informational"
        if arm in dec:
            verdict = "passes" if dec[arm]["passes"] else "fails"
        elif arm == "weather_oracle":
            verdict = "ceiling only"
        elif arm == "retained" and s["combined"]:
            verdict = "passes" if s["combined"]["decision"]["passes"] else "fails"
        lines.append(f"| {arm} | {cell['all zones']} | {cell['low-volume zones']} | {cell['near holiday']} | "
                     f"{float(mae.iloc[0]):.4f} | {ratio:.2f}x | {verdict} |")  # fmt: skip
    lines += ["", f"**Adopted:** {', '.join(s['adopted']) or 'none: no external group met the rule'}", "",
              "## Coverage in the test windows", "", "| Group | Column | Missing | Non-zero |",
              "|---|---|---|---|"]  # fmt: skip
    for _, c in cov.iterrows():
        lines.append(
            f"| {c['group']} | {c['column']} | {c['missing_share']:.1%} | {c['nonzero_share']:.1%} |"
        )
    path = out / "phase2_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
