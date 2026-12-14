"""Phase 9 out-of-time validation on 2026 (ADR-0021).

    metropulse --profile extended phase9 --stage freeze     # development data only
    metropulse --profile extended phase1 --stage holdout    # the single scoring of 2026
    metropulse --profile extended phase9 --stage analyse    # reads the holdout's saved predictions

`freeze` hashes every decision file, fits and saves the frozen static model, and computes the 2025
reference (the same recipe, the same model age, one year earlier). The holdout refuses to run
unless the hashes still match, and scores with the saved model instead of a refit. `analyse`
only reads the saved 2026 predictions; once it has run, a rerun needs `--incident` with a reason,
which is recorded (ADR-0021 rules).
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from metropulse import phase1
from metropulse.config import Settings
from metropulse.evaluation import block_bootstrap, compare, make_fold
from metropulse.ops import git_commit, log, run_metadata, write_json
from metropulse.research import _research, segments_from

REPS = 9999
ALPHA = 0.05
CADENCES = ("static", "quarterly", "monthly", "triggered")
SHIFT_FEATURES = ("y_origin", "y_roll24", "y_roll168", "city_origin", "wait_p50_origin")
KEEP = ["zone", "horizon", "target_time", "target_date", "target", "borough_name",
        "y_same_hour_last_week", "y_same_hour_4wk_median", "y_roll168"]  # fmt: skip


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "phase9"
    d.mkdir(parents=True, exist_ok=True)
    return d


def work_dir(settings: Settings) -> Path:
    d = phase1.work_dir(settings).parent / "phase9"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision_files(settings: Settings) -> dict[str, Path]:
    """Every file a development choice lives in (ADR-0021 freeze)."""
    gen = settings.paths.reports_dir / "generated"
    act = gen / "actual" / settings.profile
    p1 = act / "phase1"
    return {
        "phase1_selection": p1 / "select_summary.json",
        "phase1_cadence": p1 / "drift_summary.json",
        **{f"phase1_hpo_{f}": p1 / f"hpo_{f}.json" for f in ("lightgbm", "xgboost", "catboost")},
        "incumbent_params": gen / "actual" / "study" / "research" / "best_params.json",
        "phase2_decision": act / "phase2" / "phase2_summary.json",
        "phase4_decision": act / "phase4" / "phase4_summary.json",
        "phase5_decision": gen / "synthetic" / settings.profile / "phase5" / "phase5_summary.json",
        "phase6_thresholds": act / "phase6" / "phase6_monitor.json",
    }


def reference_period(settings: Settings) -> tuple[date, date]:
    """The holdout's months one year earlier (2025-01-01 to 2025-10-31 for the extended profile)."""
    r = _research(settings)
    start = r.dev_end + timedelta(days=1)
    return start.replace(year=start.year - 1), r.final_end.replace(year=r.final_end.year - 1)


def tree_is_clean() -> bool:
    return git_commit()["dirty"] is False


def code_state() -> dict[str, Any]:
    """Git tree hash of src/ at HEAD and whether src/ has uncommitted changes. The freeze's own
    outputs must be committed afterwards, so HEAD moves; the code tree must not (ADR-0021)."""
    import subprocess

    root = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()  # fmt: skip

    return {
        "src_tree": git("rev-parse", "HEAD:src"),
        "src_dirty": git("status", "--porcelain", "--", "src") != "",
    }


def _frozen_paths(settings: Settings) -> tuple[Path, Path]:
    return out_dir(settings) / "frozen.json", work_dir(settings) / "frozen_static.pkl"


def _frame(settings: Settings, geo: dict[str, Any], groups: list[str]) -> pd.DataFrame:
    from metropulse import external, phase2

    df = phase1.dev_frame(settings, geo)
    if groups:
        df = external.add_external(
            df, external.load_tables(settings), phase2.boroughs(settings), groups
        )
    return df


def _choices(settings: Settings) -> dict[str, Any]:
    from metropulse import phase2, phase4

    out = phase1.out_dir(settings)
    winner = str(json.loads((out / "select_summary.json").read_text("utf-8"))["winner"])
    return {
        "winner": winner,
        "recipe": winner if winner in phase1.CADENCE_RECIPES else "lgb_incumbent",
        "cadence": str(
            json.loads((out / "drift_summary.json").read_text("utf-8"))["adopted_cadence"]
        ),
        "external": phase2.adopted_groups(settings),
        "interval_method": phase4.adopted_method(settings),
    }


def reference_frame(
    rows: pd.DataFrame, preds: dict[str, np.ndarray], seg: pd.Series
) -> pd.DataFrame:
    """Prediction table shared by the 2025 reference and the 2026 holdout."""
    from metropulse.baselines import hist_median_4wk, seasonal_naive, with_fallback
    from metropulse.phase6 import MONITORED

    p = rows[[c for c in dict.fromkeys([*KEEP, *SHIFT_FEATURES, *MONITORED]) if c in rows]].copy()
    for name, v in preds.items():
        p[name] = v
    p["seasonal_naive"] = with_fallback(seasonal_naive(p), p)
    p["hist_median_4wk"] = with_fallback(hist_median_4wk(p), p)
    p["segment"] = p["zone"].map(seg).fillna("under_1_per_h")
    return p


def freeze(settings: Settings, geo: dict[str, Any]) -> dict[str, Any]:
    """Hash the decisions, save the frozen static model, compute the 2025 reference.
    Development data only: nothing after the development end is loaded."""
    meta_path, model_path = _frozen_paths(settings)
    if (phase1.out_dir(settings) / "holdout_started.json").exists():
        raise RuntimeError("the holdout has started: the freeze can no longer change (ADR-0021)")
    if not tree_is_clean():
        raise RuntimeError("commit every change first: the freeze records one commit (ADR-0021)")
    files = decision_files(settings)
    missing = [k for k, p in files.items() if not p.exists()]
    if missing:
        raise RuntimeError(f"decisions missing, cannot freeze: {missing}")
    r = _research(settings)
    ch = _choices(settings)
    from metropulse import external

    extra = tuple(c for g in ch["external"] for c in external.GROUPS[g])
    df = _frame(settings, geo, ch["external"])
    if df["target_date"].max() > r.dev_end:  # e.g. a stale cached frame built under another config
        raise RuntimeError(
            "the development frame reaches past dev_end: rebuild dev_features.parquet"
        )
    origin = r.dev_end + timedelta(days=1)
    models, seconds, v_mae = phase1.fit_recipe(settings, ch["recipe"], df, origin, extra)
    with model_path.open("wb") as f:
        pickle.dump((models, seconds, v_mae), f)
    # training window of the frozen model: the reference distribution for feature shift
    m = make_fold("frozen", origin, r).masks(df["target_date"])
    train = df[m["train"]]
    train[list(SHIFT_FEATURES)].to_parquet(work_dir(settings) / "frozen_train_features.parquet")
    # 2025 reference: the same recipe at the same age, one year earlier
    ref_start, ref_end = reference_period(settings)
    ref = phase1.cadence_predictions(settings, df, ch["recipe"], ref_start, ref_end, {}, extra)
    m25 = make_fold("ref", ref_start, r).masks(df["target_date"])
    p = reference_frame(
        ref["rows"], {f"winner_{c}": ref[c] for c in CADENCES}, segments_from(df[m25["train"]])
    )
    p.to_parquet(work_dir(settings) / "reference_2025.parquet")
    meta = {**ch, "static_origin": str(origin), "static_valid_mae": v_mae, "static_fit_seconds": seconds,
            "model_sha256": sha256(model_path), "decisions": {k: sha256(f) for k, f in files.items()},
            "reference_2025": {"period": [str(ref_start), str(ref_end)], "rows": len(p),
                               "trigger_origins": ref.get("trigger_origins", [])},
            "src_tree": code_state()["src_tree"], "run": run_metadata(settings), "dev_data_only": True}  # fmt: skip
    write_json(meta_path, meta)
    log(
        "phase9.freeze", recipe=ch["recipe"], cadence=ch["cadence"], model=meta["model_sha256"][:12]
    )
    return meta


def load_frozen(settings: Settings) -> tuple[dict[str, Any], tuple[list[Any], float, float]]:
    """The freeze record and model, after checking nothing changed since (ADR-0021).
    Raises before the holdout marker is written, so a refusal spends nothing."""
    meta_path, model_path = _frozen_paths(settings)
    if not meta_path.exists() or not model_path.exists():
        raise RuntimeError("no freeze record: run `phase9 --stage freeze` first (ADR-0021)")
    meta = json.loads(meta_path.read_text("utf-8"))
    changed = [
        k
        for k, p in decision_files(settings).items()
        if not p.exists() or sha256(p) != meta["decisions"].get(k)
    ]
    if changed:
        raise RuntimeError(f"decisions changed since the freeze: {changed}")
    code = code_state()
    if code["src_dirty"] or code["src_tree"] != meta["src_tree"]:
        raise RuntimeError("the code under src/ changed since the freeze (or is uncommitted)")
    if sha256(model_path) != meta["model_sha256"]:
        raise RuntimeError("the frozen model file changed since the freeze")
    now = _choices(settings)
    if any(now[k] != meta[k] for k in now):
        raise RuntimeError("the adopted choices differ from the freeze record")
    with model_path.open("rb") as f:
        model = pickle.load(f)
    return meta, model


# ---------------------------------------------------------------- analysis helpers


def _daily(p: pd.DataFrame, col: str) -> pd.Series:
    return (p[col] - p["target"]).abs().groupby(p["target_date"]).sum()


def _draws(values: list[pd.Series], seed: int) -> list[np.ndarray]:
    """Block-bootstrap sums over one set of days: one array of REPS resampled sums per series."""
    idx = block_bootstrap([np.arange(len(values[0]))], 7, REPS, seed)
    arrs = [v.to_numpy(float) for v in values]
    return [np.array([a[i].sum() for i in idx]) for a in arrs]


def _p_two_sided(draws: np.ndarray, null: float) -> float:
    """Percentile-bootstrap p-value, floored at 1/(B+1)."""
    tail = min(np.mean(draws >= null), np.mean(draws <= null))
    return float(max(min(1.0, 2 * tail), 1 / (REPS + 1)))


def skill_ratio(p26: pd.DataFrame, p25: pd.DataFrame, model: str, seed: int) -> dict[str, float]:
    """Q1: (MAE model / MAE seasonal naive) in 2026 over the same in 2025; each year resampled
    independently with 7-day blocks."""
    s = {}
    for year, p, sd in ((2026, p26, seed), (2025, p25, seed + 1)):
        m, n = _draws([_daily(p, model), _daily(p, "seasonal_naive")], sd)
        s[year] = (m / n, _daily(p, model).sum() / _daily(p, "seasonal_naive").sum())
    draws = s[2026][0] / s[2025][0]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"skill_2026": float(s[2026][1]), "skill_2025": float(s[2025][1]),
            "ratio": float(s[2026][1] / s[2025][1]), "ci_low": float(lo), "ci_high": float(hi),
            "p": _p_two_sided(draws, 1.0)}  # fmt: skip


def coverage_test(
    p: pd.DataFrame, covered: np.ndarray, level: float, seed: int
) -> dict[str, float]:
    """Q3: empirical coverage with a 7-day block bootstrap over days."""
    hits = pd.Series(covered.astype(float)).groupby(p["target_date"].to_numpy()).sum()
    n = pd.Series(1.0, index=p.index).groupby(p["target_date"].to_numpy()).sum()
    h, c = _draws([hits, n], seed)
    draws = h / c
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"coverage": float(covered.mean()), "nominal": level, "ci_low": float(lo),
            "ci_high": float(hi), "p": _p_two_sided(draws, level)}  # fmt: skip


def _ratio_p(p: pd.DataFrame, model: str, ref: str, seed: int) -> dict[str, float]:
    """Q2: compare() plus a bootstrap p-value from the same kind of resamples."""
    c = compare(p.assign(fold="holdout"), model, ref, 7, REPS, seed)
    a, b = _draws([_daily(p, model), _daily(p, ref)], seed)
    return {**c, "p": _p_two_sided(a / b, 1.0)}


def period_month(target_date: pd.Series) -> pd.Series:
    """1 for the first month of the scored period, 2 for the next... (January = 1 in both 2025 and
    2026), so the two years are compared month for month."""
    m = pd.to_datetime(target_date).dt.to_period("M")
    return (m - m.min()).map(lambda d: d.n + 1).astype(int)


def accuracy_slices(p: pd.DataFrame, models: list[str], year: int, cbd: list[int]) -> pd.DataFrame:
    """MAE and WAPE for every model by month, horizon, segment, borough, hour and congestion zone."""
    q = p.assign(month=period_month(p["target_date"]),
                 hour=pd.to_datetime(p["target_time"]).dt.hour,
                 congestion_zone=p["zone"].isin(cbd).map({True: "inside", False: "outside"}))  # fmt: skip
    rows = []
    for dim in ("all", "month", "horizon", "segment", "borough_name", "hour", "congestion_zone"):
        groups = [("all", q)] if dim == "all" else list(q.groupby(dim))
        for key, g in groups:
            y = g["target"].to_numpy(float)
            for m in models:
                e = np.abs(g[m].to_numpy(float) - y)
                rows.append({"year": year, "dim": dim, "slice": str(key), "model": m, "rows": len(g),
                             "mae": float(e.mean()), "abs_error": float(e.sum()), "target": float(y.sum()),
                             "wape": float(e.sum() / y.sum()) if y.sum() > 0 else float("nan")})  # fmt: skip
    return pd.DataFrame(rows)


def psi_table(train: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    from metropulse.monitoring import psi

    month = pd.to_datetime(p["target_date"]).dt.strftime("%Y-%m")
    return pd.DataFrame([{"month": m, "feature": f, "psi": psi(train[f].dropna().to_numpy(float),
                                                               g[f].dropna().to_numpy(float))}
                         for m, g in p.groupby(month) for f in SHIFT_FEATURES if f in g])  # fmt: skip


def target_shift(p26: pd.DataFrame, p25: pd.DataFrame) -> pd.DataFrame:
    """Each 2026 month's zone-hour demand against the same month of 2025 (horizon-1 rows: one per
    zone-hour)."""
    rows = []
    a, b = p26[p26["horizon"] == 1], p25[p25["horizon"] == 1]
    ma, mb = period_month(a["target_date"]), period_month(b["target_date"])
    for m in sorted(ma.unique()):
        x, y = a.loc[ma == m, "target"].to_numpy(float), b.loc[mb == m, "target"].to_numpy(float)
        if len(x) and len(y):
            ks = stats.ks_2samp(x, y)
            rows.append({"month": int(m), "mean_2026": float(x.mean()), "mean_2025": float(y.mean()),
                         "total_change_pct": float((x.sum() / y.sum() - 1) * 100),
                         "wasserstein": float(stats.wasserstein_distance(x, y)),
                         "ks": float(ks.statistic), "ks_p": float(ks.pvalue)})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- analyse


def _marker(settings: Settings, stage: str, incident: str | None) -> None:
    """A stage that reads 2026 runs once; a rerun needs a recorded reason (ADR-0021)."""
    path = out_dir(settings) / f"{stage}_done.json"
    if path.exists():
        if not incident:
            raise RuntimeError(
                f"{stage} already ran on 2026; rerun only with --incident '<reason>' (ADR-0021)"
            )
        log_path = out_dir(settings) / "incidents.json"
        log_ = json.loads(log_path.read_text("utf-8")) if log_path.exists() else []
        log_.append({"stage": stage, "reason": incident, "previous": json.loads(path.read_text("utf-8")),
                     "run": run_metadata(settings)})  # fmt: skip
        write_json(log_path, log_)


def analyse(settings: Settings, incident: str | None = None) -> dict[str, Any]:
    from metropulse import policy
    from metropulse.phase5_analysis import holm

    if not (phase1.out_dir(settings) / "holdout.json").exists():
        raise RuntimeError("the holdout has not been scored (phase1 --stage holdout)")
    _marker(settings, "analyse", incident)
    meta = json.loads(_frozen_paths(settings)[0].read_text("utf-8"))
    seed = settings.seed
    p26 = pd.read_parquet(phase1.work_dir(settings) / "holdout_predictions.parquet")
    p25 = pd.read_parquet(work_dir(settings) / "reference_2025.parquet")
    adaptive = f"winner_{meta['cadence']}"
    out = out_dir(settings)

    q1 = skill_ratio(p26, p25, "winner_static", seed)
    q2 = _ratio_p(p26, adaptive, "winner_static", seed + 2) if meta["cadence"] != "static" else None
    cov = np.load(phase1.work_dir(settings) / "holdout_quantiles.npz")
    from metropulse import probabilistic as pr

    q_adapt, q_frozen = cov["adaptive"], cov["frozen"]
    lo, hi = pr.PAIRS[0.8]
    y = p26["target"].to_numpy(float)
    q3 = coverage_test(p26, (y >= q_adapt[:, lo]) & (y <= q_adapt[:, hi]), 0.8, seed + 3)
    confirm: dict[str, Any] = {
        "q1_skill_vs_2025": q1,
        "q2_adaptive_vs_frozen": q2,
        "q3_coverage_80": q3,
    }
    pvals = {k: v["p"] for k, v in confirm.items() if v is not None}
    policy_file = out / "policy_2026.json"  # Q4 comes from the policy replay
    if not policy_file.exists():
        raise RuntimeError(
            "run the 2026 policy replay first: Holm covers all four questions (ADR-0021)"
        )
    confirm["q4_policy_vs_static"] = json.loads(policy_file.read_text("utf-8"))["confirmatory"]
    pvals["q4_policy_vs_static"] = confirm["q4_policy_vs_static"]["p"]
    adj = dict(zip(pvals, holm(list(pvals.values())), strict=True))

    # exploratory
    models = [
        "winner_static",
        *[f"winner_{c}" for c in CADENCES[1:]],
        "seasonal_naive",
        "hist_median_4wk",
    ]
    models = [m for m in models if m in p26 and m in p25]
    cbd = policy.cbd_zones(settings)
    acc = pd.concat(
        [accuracy_slices(p25, models, 2025, cbd), accuracy_slices(p26, models, 2026, cbd)]
    )
    acc.to_csv(out / "accuracy_slices.csv", index=False)
    cad = pd.DataFrame([{"year": yr, "cadence": c, **compare(p.assign(fold=str(yr)), f"winner_{c}", "winner_static", 7, REPS, seed)}
                        for yr, p in ((2025, p25), (2026, p26)) for c in CADENCES[1:] if f"winner_{c}" in p])  # fmt: skip
    cad.to_csv(out / "cadence_comparisons.csv", index=False)
    age = acc[(acc["dim"] == "month") & acc["model"].isin(["winner_static", adaptive])].pivot_table(
        index=["year", "slice"], columns="model", values="mae").reset_index()  # fmt: skip
    age["static_over_adaptive"] = age["winner_static"] / age[adaptive]
    age.to_csv(out / "model_age.csv", index=False)
    iv = []
    for name, q in (("adaptive", q_adapt), ("frozen", q_frozen)):
        s = pr.scores(y, q)
        for dim, key in (("all", np.zeros(len(y), int)), ("month", period_month(p26["target_date"]).to_numpy()),
                         ("horizon", p26["horizon"].to_numpy()), ("segment", p26["segment"].to_numpy())):  # fmt: skip
            for k, g in s.groupby(key):
                iv.append({"calibration": name, "dim": dim, "slice": str(k), **pr.summarise(g)})
    pd.DataFrame(iv).to_csv(out / "intervals_frozen_vs_adaptive.csv", index=False)
    train = pd.read_parquet(work_dir(settings) / "frozen_train_features.parquet")
    psi = psi_table(train, p26)
    psi.to_csv(out / "feature_psi.csv", index=False)
    tgt = target_shift(p26, p25)
    tgt.to_csv(out / "target_shift.csv", index=False)
    monthly_ratio = (
        age[age["year"] == 2026].set_index("slice")["winner_static"]
        / age[age["year"] == 2025].set_index("slice")["winner_static"]
    )
    mean_psi = psi.groupby(period_month(psi["month"]).astype(str).to_numpy())["psi"].mean()
    both = pd.concat([monthly_ratio.rename("mae_ratio"), mean_psi.rename("psi")], axis=1).dropna()
    rho = (
        float(stats.spearmanr(both["mae_ratio"], both["psi"]).statistic)
        if len(both) > 2
        else float("nan")
    )

    summary = {"frozen": {k: meta[k] for k in ("winner", "recipe", "cadence", "external", "interval_method", "model_sha256")},
               "confirmatory": confirm, "holm_adjusted_p": adj, "family_alpha": ALPHA,
               "conclusions": conclusions(confirm, adj),
               "exploratory": {"spearman_monthly_mae_ratio_vs_psi": rho, "months": len(both)},
               "run": run_metadata(settings), "reps": REPS}  # fmt: skip
    write_json(out / "phase9_summary.json", summary)
    write_json(out / "analyse_done.json", {"run": summary["run"]})
    log("phase9.analyse", holm_adjusted_p={k: round(v, 4) for k, v in adj.items()})
    return summary


def conclusions(confirm: dict[str, Any], adj: dict[str, float]) -> dict[str, str]:
    """Mechanical reading of each confirmatory question at the Holm-adjusted level."""
    out = {}
    q1 = confirm["q1_skill_vs_2025"]
    sig = adj.get("q1_skill_vs_2025", 1) < ALPHA
    out["q1"] = (
        ("lost skill against 2025" if q1["ratio"] > 1 else "gained skill against 2025")
        if sig
        else "no detectable change in skill against 2025"
    )
    q2 = confirm["q2_adaptive_vs_frozen"]
    if q2 is None:
        out["q2"] = "static cadence adopted: no adaptive model to compare"
    else:
        sig = adj.get("q2_adaptive_vs_frozen", 1) < ALPHA
        out["q2"] = (
            (
                "adaptive retraining more accurate"
                if q2["ratio"] < 1
                else "adaptive retraining less accurate"
            )
            if sig
            else "no detectable difference"
        )
    q3 = confirm["q3_coverage_80"]
    sig = adj.get("q3_coverage_80", 1) < ALPHA
    out["q3"] = (
        ("under-covers" if q3["coverage"] < q3["nominal"] else "over-covers")
        if sig
        else "coverage consistent with 80%"
    )
    q4 = confirm["q4_policy_vs_static"]
    sig = adj.get("q4_policy_vs_static", 1) < ALPHA
    out["q4"] = (
        (
            "still lower simulated cost than the no-forecast policy"
            if q4["diff"] < 0
            else "higher simulated cost than the no-forecast policy"
        )
        if sig
        else "no detectable difference from the no-forecast policy"
    )
    return out


# ---------------------------------------------------------------- 2026 policy replay (simulation)

REPLAY_WINDOWS = (("winter_2026", date(2026, 1, 5)), ("late_winter_2026", date(2026, 2, 9)),
                  ("spring_2026", date(2026, 4, 6)), ("summer_2026", date(2026, 7, 6)),
                  ("fall_2026", date(2026, 10, 5)))  # fmt: skip
REPLAY_DAYS = 14
REPLAY_OD_MONTHS = ("2025-10", "2025-11", "2025-12")
REPLAY_OD = "od_replay_2026"
NO_FORECAST = "static_historical"
REPLAY_BASE = ("static_historical", "seasonal_naive", "median_4wk", "lgb_point", "oracle_hindsight")


def replay_settings(settings: Settings) -> Settings:
    """The Phase 5 configuration with the 2026 windows and late-2025 OD months (ADR-0021)."""
    from metropulse.config import FleetWindow, OptimizationConfig
    from metropulse.od import require_optimization

    opt = require_optimization(settings)
    windows = [FleetWindow(name=n, start=s, days=REPLAY_DAYS) for n, s in REPLAY_WINDOWS]
    new = OptimizationConfig.model_validate({**opt.model_dump(), "od_months": REPLAY_OD_MONTHS, "eval_start": windows[0].start,
                                              "windows": [w.model_dump() for w in windows]})  # fmt: skip
    return settings.model_copy(update={"optimization": new})


def build_replay_od(settings: Settings) -> dict[str, Any]:
    """OD flows and travel times from 2025-10..12: development data, before every 2026 window."""
    from metropulse.od import build_od

    return build_od(replay_settings(settings), name=REPLAY_OD)


def replay_predictions(settings: Settings) -> pd.DataFrame:
    """Forecasts the simulator sees: the holdout's adopted point forecast with its adaptive
    intervals for 2026, and Phase 4's development predictions for the January window's
    December 2025 calibration weeks (ADR-0021 amendment 1)."""
    from metropulse import phase5
    from metropulse import probabilistic as pr

    out = phase1.out_dir(settings)
    point = json.loads((out / "holdout_intervals.json").read_text("utf-8"))["point_column"]
    p = pd.read_parquet(phase1.work_dir(settings) / "holdout_predictions.parquet",
                        columns=["zone", "horizon", "target_time", point])  # fmt: skip
    q = np.load(phase1.work_dir(settings) / "holdout_quantiles.npz")["adaptive"]
    hold = p.rename(columns={point: "pred"}).reset_index(drop=True)
    hold[[f"q{t}" for t in pr.TAUS]] = q
    first = pd.Timestamp(REPLAY_WINDOWS[0][1]) - pd.Timedelta(weeks=phase5.CALIBRATION_WEEKS)
    dev = phase5.load_predictions(
        settings, first, pd.Timestamp(_research(settings).dev_end) + pd.Timedelta(days=1)
    )
    return pd.concat([dev, hold[dev.columns]], ignore_index=True)


def policy_pairs(
    days: pd.DataFrame, base25: pd.DataFrame, names: Sequence[str], seed: int
) -> pd.DataFrame:
    """Paired cost of every policy against the no-forecast policy and `lgb_point`, by year."""
    from metropulse.phase5_analysis import PRIMARY, paired

    pairs = []
    for year, d in ((2026, days), (2025, base25)):
        for pol in names:
            if pol == NO_FORECAST or pol not in set(d["policy"]):
                continue
            for ref in (NO_FORECAST, "lgb_point"):
                if pol != ref and ref in set(d["policy"]):
                    pairs.append({"year": year, "policy": pol, "reference": ref,
                                  **paired(d[d["policy"] == pol], d[d["policy"] == ref], PRIMARY, seed)})  # fmt: skip
    return pd.DataFrame(pairs)


def correct_q4(settings: Settings, incident: str | None = None) -> dict[str, Any]:
    """Recompute the policy p-values and Holm from the saved daily results with the corrected
    sign-flip test (ADR-0021 amendment 3). The files of the original run are left untouched."""
    from metropulse.phase5_analysis import holm

    out = out_dir(settings)
    path = out / "q4_correction.json"
    if path.exists():
        raise RuntimeError("the Q4 correction has already been applied (ADR-0021 amendment 3)")
    if not incident:
        raise RuntimeError("the Q4 correction needs --incident '<reason>' (ADR-0021 amendment 3)")
    summary = json.loads((out / "phase9_summary.json").read_text("utf-8"))
    pol = json.loads((out / "policy_2026.json").read_text("utf-8"))
    gen = settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "phase5"
    base25 = pd.read_csv(gen / "policy_days.csv")
    new = policy_pairs(pd.read_csv(out / "policy_days_2026.csv"),
                       base25[base25["experiment"] == "base"], pol["policies"], settings.seed)  # fmt: skip
    old = pd.read_csv(out / "policy_pairs.csv")
    same = ["diff", "ci_low", "ci_high", "days", "clusters"]
    ids = ["year", "policy", "reference"]
    if not (new[ids].equals(old[ids]) and np.allclose(new[same], old[same], rtol=1e-9)):
        raise RuntimeError("the saved daily results do not reproduce the original differences")
    row = new[(new["year"] == 2026) & (new["policy"] == pol["q4_policy"])
              & (new["reference"] == NO_FORECAST)].iloc[0]  # fmt: skip
    confirm = {**summary["confirmatory"], "q4_policy_vs_static": row.drop(ids).to_dict()}
    pvals = {k: v["p"] for k, v in confirm.items() if v is not None}
    adj = dict(zip(pvals, holm(list(pvals.values())), strict=True))
    res = {"as_run": {"confirmatory": summary["confirmatory"]["q4_policy_vs_static"],
                      "holm_adjusted_p": summary["holm_adjusted_p"], "conclusions": summary["conclusions"]},
           "corrected": {"confirmatory": confirm["q4_policy_vs_static"], "holm_adjusted_p": adj,
                         "conclusions": conclusions(confirm, adj)},
           "run": run_metadata(settings)}  # fmt: skip
    new.to_csv(out / "policy_pairs_corrected.csv", index=False)
    log_path = out / "incidents.json"
    entries = json.loads(log_path.read_text("utf-8")) if log_path.exists() else []
    entries.append({"stage": "q4", "reason": incident,
                    "previous": json.loads((out / "analyse_done.json").read_text("utf-8")),
                    "run": res["run"]})  # fmt: skip
    write_json(log_path, entries)
    write_json(path, res)  # last: the correction is complete
    return res


def policy_replay(settings: Settings, incident: str | None = None) -> dict[str, Any]:
    """Simulate the Phase 5 policies on the 2026 windows from the frozen forecasts. SIMULATED."""
    from metropulse import phase5
    from metropulse.contracts import check
    from metropulse.od import load_network
    from metropulse.phase5_analysis import PRIMARY

    if not (phase1.out_dir(settings) / "holdout.json").exists():
        raise RuntimeError("the holdout has not been scored (phase1 --stage holdout)")
    _marker(settings, "policy", incident)
    gen = settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "phase5"
    adopted = str(
        json.loads((gen / "phase5_summary.json").read_text("utf-8"))["decision"]["adopted_policy"]
    )
    names = tuple(dict.fromkeys([*REPLAY_BASE[:-1], adopted, REPLAY_BASE[-1]]))
    rs = replay_settings(settings)
    gold = settings.paths.data_dir / "gold" / settings.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    from metropulse.od import od_dir

    if not (od_dir(rs, REPLAY_OD) / "od_summary.json").exists():
        build_replay_od(settings)  # development months only
    net = load_network(rs, pd.read_parquet(check("zones", gold / "zones.parquet")), REPLAY_OD)
    preds = replay_predictions(settings)
    cfg = phase5.base_cfg(rs)
    # a stopped run resumes from finished windows, but only ones built from these same inputs
    key = hashlib.sha256(json.dumps([int(pd.util.hash_pandas_object(preds).sum()), names,
                                     str(cfg)], default=str).encode()).hexdigest()  # fmt: skip
    frames = []
    for w in rs.optimization.windows:  # type: ignore[union-attr]
        path = work_dir(settings) / f"replay_{w.name}.parquet"
        tag = path.with_suffix(".key")
        if (
            path.exists()
            and tag.exists()
            and tag.read_text("utf-8") == f"{key}|{w}"
            and incident is None
        ):
            frames.append(pd.read_parquet(path))
            continue
        win = phase5.Window(rs, panel, net, w, preds)
        rows, _ = phase5.simulate(win, cfg, names, win.days, "replay_2026")
        rows.to_parquet(path, index=False)
        tag.write_text(f"{key}|{w}", encoding="utf-8")  # last: the window is complete
        frames.append(rows)
        log("phase9.replay_window", window=w.name, days=len(win.days))
    days = pd.concat(frames, ignore_index=True)
    out = out_dir(settings)
    days.to_csv(out / "policy_days_2026.csv", index=False)
    base25 = pd.read_csv(gen / "policy_days.csv")  # Phase 5's analysed development results
    base25 = base25[base25["experiment"] == "base"]
    pairs_df = policy_pairs(days, base25, names, settings.seed)
    pairs_df.to_csv(out / "policy_pairs.csv", index=False)
    # if Phase 5 adopted the no-forecast policy itself, Q4 tests the forecast-driven reference
    tested = adopted if adopted != NO_FORECAST else "lgb_point"  # ADR-0021 amendment 1
    conf = pairs_df[
        (pairs_df["year"] == 2026)
        & (pairs_df["policy"] == tested)
        & (pairs_df["reference"] == NO_FORECAST)
    ]
    res: dict[str, Any] = {"provenance": "synthetic", "adopted_policy": adopted, "q4_policy": tested, "policies": list(names),
           "windows": [[n, str(s)] for n, s in REPLAY_WINDOWS], "od_months": list(REPLAY_OD_MONTHS),
           "metric": PRIMARY, "confirmatory": conf.iloc[0].drop(["year", "policy", "reference"]).to_dict(),
           "mean_by_policy_2026": days.groupby("policy")[PRIMARY].mean().to_dict(),
           "run": run_metadata(settings)}  # fmt: skip
    write_json(out / "policy_2026.json", res)
    write_json(out / "policy_done.json", {"run": res["run"]})
    log("phase9.policy", adopted=adopted, diff=round(float(res["confirmatory"]["diff"]), 3))
    return res


# ---------------------------------------------------------------- Phase 6 monitor replayed on 2026

MONITOR_DAYS = (date(2026, 1, 1), date(2026, 10, 31))
MONITOR_WEEKS = (date(2026, 1, 5), date(2026, 10, 19))  # Mondays with a full week of targets


def monitor_replay(settings: Settings, incident: str | None = None) -> dict[str, Any]:
    """The Phase 6 monitor on 2026 with its 2024 calibration (ADR-0021). Thresholds are recomputed
    from the same 2024 calibration windows and checked against the frozen Phase 6 values."""
    from metropulse import phase6
    from metropulse import probabilistic as pr

    if not (phase1.out_dir(settings) / "holdout.json").exists():
        raise RuntimeError("the holdout has not been scored (phase1 --stage holdout)")
    _marker(settings, "monitor", incident)
    frozen = json.loads((phase6.out_dir(settings) / "phase6_monitor.json").read_text("utf-8"))
    primary = str(frozen["primary_drift_statistic"])
    point = json.loads((phase1.out_dir(settings) / "holdout_intervals.json").read_text("utf-8"))[
        "point_column"
    ]
    hold = pd.read_parquet(phase1.work_dir(settings) / "holdout_predictions.parquet")
    weeks = phase6.mondays(*phase6.CAL_WEEKS) + phase6.mondays(*MONITOR_WEEKS)
    seed = settings.seed

    h1 = hold[hold["horizon"] == 1].assign(target_date=lambda d: pd.to_datetime(d["target_date"]))
    feats = pd.concat([phase6.feature_rows(settings), h1[["target_time", "target_date", *phase6.MONITORED]]],
                      ignore_index=True)  # fmt: skip
    fv = phase6.feature_drift_values(feats, weeks, seed)
    fam, fam_info = phase6.family(fv[fv["stat"] == primary][["window", "component", "value"]],
                                  log_scale=True, floor=phase6.LOG_FLOOR)  # fmt: skip
    miss, miss_info = phase6.missingness_family(fv)

    dev = phase6.replay_frame(settings)
    t = hold["target_time"]
    new = hold.assign(pred=hold[point], snaive=hold["seasonal_naive"],
                      week=t.dt.normalize() - pd.to_timedelta(t.dt.dayofweek, "D"))  # fmt: skip
    rows = pd.concat([dev, new[[c for c in dev.columns if c in new]]], ignore_index=True)
    pfam, pfam_info = phase6.family(phase6.prediction_drift_values(rows, weeks, primary),
                                    log_scale=True, floor=phase6.LOG_FLOOR)  # fmt: skip
    daily, cusum_info = phase6.cusum_monitor(phase6.daily_concept(rows), seed, MONITOR_DAYS)

    q = np.load(phase1.work_dir(settings) / "holdout_quantiles.npz")["adaptive"]
    lo, hi = pr.PAIRS[0.8]
    y = hold["target"].to_numpy(float)
    wk = hold["target_time"].dt.normalize() - pd.to_timedelta(hold["target_time"].dt.dayofweek, "D")
    cov = pd.Series((y >= q[:, lo]) & (y <= q[:, hi])).groupby(wk.to_numpy()).mean()
    band = frozen["coverage"]["band"]
    cov_w = pd.DataFrame({"window": cov.index, "coverage": cov.to_numpy()})
    cov_w["alert"] = (cov_w["coverage"] < band[0]) | (cov_w["coverage"] > band[1])

    def in26(d: pd.DataFrame, name: str) -> pd.DataFrame:
        w = pd.to_datetime(d["window"])
        keep = (w >= pd.Timestamp(MONITOR_WEEKS[0])) & (w <= pd.Timestamp(MONITOR_WEEKS[1]))
        return d.loc[keep.to_numpy(), ["window", "alert"]].assign(family=name)

    parts = [(fam, "feature_drift"), (miss, "feature_missingness"), (pfam, "prediction_drift"),
             (phase6.concept_weekly(daily), "concept_drift"), (cov_w, "coverage")]  # fmt: skip
    tl = pd.concat([in26(d, n) for d, n in parts], ignore_index=True)
    out = out_dir(settings)
    tl.to_csv(out / "monitor_timeline_2026.csv", index=False)
    daily.reset_index(names="day").to_csv(out / "monitor_concept_daily.csv", index=False)
    thr_frozen = {"feature_drift": frozen["feature_drift"][primary]["threshold"],
                  "prediction_drift": frozen["prediction_drift"][primary]["threshold"],
                  "feature_missingness": frozen["feature_missingness"]["threshold"]}  # fmt: skip
    thr_now = {"feature_drift": fam_info["threshold"], "prediction_drift": pfam_info["threshold"],
               "feature_missingness": miss_info["threshold"]}  # fmt: skip
    res = {"provenance": "evaluation", "primary_drift_statistic": primary,
           "weeks_2026": len(phase6.mondays(*MONITOR_WEEKS)),
           "alert_rate_2026": tl.groupby("family")["alert"].mean().to_dict(),
           "alert_rate_2025": {f: r.get("evaluation") for f, r in frozen["alert_rates"].items()},
           "budget_per_family_week": phase6.ALPHA,
           "thresholds": {"frozen": thr_frozen, "recomputed": thr_now,
                          "identical": all(np.isclose(thr_frozen[k], thr_now[k]) for k in thr_now)},
           "coverage_band": band, "concept_drift": cusum_info, "run": run_metadata(settings)}  # fmt: skip
    write_json(out / "monitor_2026.json", res)
    write_json(out / "monitor_done.json", {"run": res["run"]})
    log("phase9.monitor", thresholds_identical=res["thresholds"]["identical"])
    return res


# ---------------------------------------------------------------- report


_md = phase1._md


def _ci(d: dict[str, Any], key: str, pct: bool = False) -> str:
    def f(x: float) -> str:
        return f"{100 * x:.1f}%" if pct else f"{x:.3f}"

    return f"{f(d[key])} [{f(d['ci_low'])}, {f(d['ci_high'])}]"


def write_report(settings: Settings) -> Path:
    """phase9_report.md from the stage outputs. Every number is read from a file."""
    out = out_dir(settings)
    s = json.loads((out / "phase9_summary.json").read_text("utf-8"))
    pol = json.loads((out / "policy_2026.json").read_text("utf-8"))
    mon = json.loads((out / "monitor_2026.json").read_text("utf-8"))
    frozen = json.loads((out / "frozen.json").read_text("utf-8"))
    c, adj, con = s["confirmatory"], s["holm_adjusted_p"], s["conclusions"]
    fix_path, q4_note, pairs_file = out / "q4_correction.json", [], "policy_pairs.csv"
    if fix_path.exists():  # ADR-0021 amendment 3: both versions shown, the corrected one concludes
        fix = json.loads(fix_path.read_text("utf-8"))
        new, pairs_file = fix["corrected"], "policy_pairs_corrected.csv"
        q4_note = [
            f"Q4's p-value is corrected (ADR-0021 amendment 3). As first run it was "
            f"{fix['as_run']['confirmatory']['p']:.4g} (Holm {fix['as_run']['holm_adjusted_p']['q4_policy_vs_static']:.4g}), "
            f"below {new['confirmatory']['p_floor']:.4g}, the smallest value a sign-flip test on "
            f"{new['confirmatory']['clusters']:.0f} clusters can give. The difference and its interval did not change.",
            "",
        ]
        c = {**c, "q4_policy_vs_static": new["confirmatory"]}
        adj, con = new["holm_adjusted_p"], new["conclusions"]
    rows = [
        (
            "Q1 skill vs 2025 (ratio of MAE/seasonal-naive)",
            _ci(c["q1_skill_vs_2025"], "ratio"),
            "q1_skill_vs_2025",
            "q1",
        )
    ]
    if c["q2_adaptive_vs_frozen"] is not None:
        rows.append(
            (
                "Q2 adaptive / frozen MAE",
                _ci(c["q2_adaptive_vs_frozen"], "ratio"),
                "q2_adaptive_vs_frozen",
                "q2",
            )
        )
    rows += [("Q3 coverage of the 80% interval", _ci(c["q3_coverage_80"], "coverage", pct=True), "q3_coverage_80", "q3"),
             (f"Q4 paired simulated cost, {pol['q4_policy']} - static_historical", _ci(c["q4_policy_vs_static"], "diff"), "q4_policy_vs_static", "q4")]  # fmt: skip
    conf = pd.DataFrame([{"question": q, "estimate [95% CI]": est, "p": c[k]["p"], "Holm p": adj[k], "reading": con[short]}
                         for q, est, k, short in rows])  # fmt: skip
    acc = pd.read_csv(out / "accuracy_slices.csv")
    allrow = (
        acc[acc["dim"] == "all"]
        .pivot_table(index="model", columns="year", values=["mae", "wape"])
        .reset_index()
    )
    allrow.columns = [" ".join(str(x) for x in col).strip() for col in allrow.columns]
    deg = acc[(acc["model"] == "winner_static") & (acc["dim"] != "all")].pivot_table(
        index=["dim", "slice"], columns="year", values="wape").reset_index()  # fmt: skip
    deg["wape_ratio_2026_vs_2025"] = deg[2026] / deg[2025]
    deg.columns = [str(x) for x in deg.columns]
    inconclusive = [
        f"- {q}: {con[short]}" for q, _, _, short in rows if con[short].startswith("no detectable")
    ]
    inc_path = out / "incidents.json"
    incidents = json.loads(inc_path.read_text("utf-8")) if inc_path.exists() else []
    lines = [
        "# Phase 9: out-of-time validation on 2026",
        "",
        "*Pre-registered in [ADR-0021](../../../../../docs/adr/0021-phase9-out-of-time-validation.md). "
        "2026-01-01 to 2026-10-31 was scored once with the frozen model. Every number below is read from "
        "the files beside this report. Policy results are SIMULATED.*",
        "",
        "## Frozen configuration",
        "",
        f"- Recipe `{frozen['recipe']}` (Phase 1 winner `{frozen['winner']}`), external groups {frozen['external'] or 'none'}, "
        f"cadence `{frozen['cadence']}`, interval method `{frozen['interval_method']}`.",
        f"- Static model trained through {frozen['static_origin']} (exclusive), SHA-256 `{frozen['model_sha256'][:16]}`, "
        f"commit `{str(frozen['run'].get('commit', ''))[:7]}`; {len(frozen['decisions'])} decision files hashed.",
        f"- 2025 reference: {frozen['reference_2025']['period'][0]} to {frozen['reference_2025']['period'][1]}, same recipe trained a year earlier.",
        "",
        "## Confirmatory questions (Holm, family-wise 5%)",
        "",
        _md(conf),
        "",
        *q4_note,
        "## Accuracy, 2026 against the 2025 reference",
        "",
        _md(allrow),
        "",
        "### Where the frozen model's error changed (WAPE by slice)",
        "",
        _md(deg),
        "",
        "## Model age: static / adaptive MAE by month",
        "",
        _md(pd.read_csv(out / "model_age.csv")),
        "",
        "## Retraining cadences against static (exploratory)",
        "",
        _md(
            pd.read_csv(out / "cadence_comparisons.csv")[
                ["year", "cadence", "ratio", "ci_low", "ci_high"]
            ]
        ),
        "",
        "## Intervals: frozen against adaptive calibration",
        "",
        _md(
            pd.read_csv(out / "intervals_frozen_vs_adaptive.csv").query("dim in ['all', 'month']")[
                ["calibration", "dim", "slice", "cov_50", "cov_80", "cov_95", "width_80", "wis"]
            ]
        ),
        "",
        "## Temporal shift",
        "",
        "Feature PSI by month against the frozen model's training window:",
        "",
        _md(
            pd.read_csv(out / "feature_psi.csv")
            .pivot_table(index="month", columns="feature", values="psi")
            .reset_index()
        ),
        "",
        "Zone-hour demand, each 2026 month against the same month of 2025:",
        "",
        _md(pd.read_csv(out / "target_shift.csv")),
        "",
        f"Spearman correlation of the monthly MAE ratio (2026/2025) with mean PSI: "
        f"{s['exploratory']['spearman_monthly_mae_ratio_vs_psi']:.2f} over {s['exploratory']['months']} months (descriptive only).",
        "",
        "### Phase 6 monitor replayed on 2026 (2024 calibration)",
        "",
        f"Thresholds recomputed from the 2024 calibration windows are identical to the frozen ones: "
        f"**{mon['thresholds']['identical']}**. Alert budget: {mon['budget_per_family_week']:.3f} per family-week.",
        "",
        _md(
            pd.DataFrame(
                {
                    "2026 alert rate": mon["alert_rate_2026"],
                    "2025 alert rate": mon["alert_rate_2025"],
                }
            ).reset_index(names="family")
        ),
        "",
        "## Allocation policies on 2026 demand (SIMULATED)",
        "",
        f"Adopted Phase 5 policy: `{pol['adopted_policy']}`. Windows: {', '.join(n for n, _ in pol['windows'])}; "
        f"OD from {', '.join(pol['od_months'])}.",
        "",
        _md(
            pd.read_csv(out / pairs_file)[
                ["year", "policy", "reference", "diff", "ci_low", "ci_high", "p", "days"]
            ]
        ),
        "",
        "## Unsuccessful, inconclusive and failed analyses",
        "",
        *(inconclusive or ["- No confirmatory question was inconclusive."]),
        *(
            [f"- Incident in `{i['stage']}`: {i['reason']}" for i in incidents]
            or ["- No stage was rerun after reading 2026."]
        ),
        "",
        "## Limitations",
        "",
        "- Ten months of one year are one realization; the comparison with 2025 has one year on each side.",
        "- The 2025 reference uses the recipe selected on 2025: it shows the same model at the same age, not an unseen benchmark.",
        "- Seasonal naive also changes in 2026, so the skill ratio mixes model degradation with changes in week-to-week predictability.",
        "- The policy replay is a simulation from the frozen forecasts, not the behaviour of a real fleet.",
        "",
    ]
    path = out / "phase9_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
