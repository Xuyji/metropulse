"""Phase 5 analysis (ADR-0017): paired comparisons, hypotheses, accuracy vs operations, Pareto
frontiers, the adoption rule and the report. Every number here is SIMULATED."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metropulse import phase5
from metropulse.charts import GRID, SERIES, TEXT2, save_figure
from metropulse.config import Settings
from metropulse.decision import _day_labels
from metropulse.ops import log, run_metadata, write_json

REPS = 9999
REFERENCE = "lgb_point"
PRIMARY = "total_cost"
HYPOTHESES = [("H1", "lgb_point", "median_4wk"), ("H2", "seasonal_naive", "median_4wk"),
              ("H3", "lgb_stochastic", "lgb_point"), ("H4", "lgb_robust_box", "lgb_point"),
              ("H5", "lgb_cvar", "lgb_stochastic"), ("H6", "lgb_point_mp", "lgb_point"),
              ("H7", "lgb_stochastic_mp", "lgb_stochastic")]  # fmt: skip
METRICS = ["total_cost", "unmet_rate", "repositioning_cost", "utilization", "borough_disparity",
           "low_volume_service_rate", "min_service_violations", "capacity_violations",
           "non_optimal_solves", "forecast_mae", "solve_seconds_mean", "solve_seconds_max"]  # fmt: skip
MAX_SOLVE_SECONDS = 60.0
TABLE = ["policy", "days", "total_cost", "unmet_rate", "repositioning_cost", "utilization",
         "borough_disparity", "low_volume_service_rate", "min_service_violations",
         "capacity_violations", "non_optimal_solves", "forecast_mae", "solve_seconds_mean",
         "solve_seconds_max"]  # fmt: skip
NOTE = ("SIMULATED: assumed fleet, costs and capacities on historical completed-trip demand. "
        "Differences are model what-ifs, not observed business impact.")  # fmt: skip


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "phase5"
    d.mkdir(parents=True, exist_ok=True)
    return d


def clusters(df: pd.DataFrame) -> pd.Series:
    """Window x ISO week: days in the same week share weather, events and weekly pattern."""
    week = pd.to_datetime(df["day"]).dt.isocalendar().week.astype(str)
    return df["window"].astype(str) + "/" + week


def paired(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, seed: int, reps: int = REPS
) -> dict[str, float]:
    """Mean of a - b over matched days, cluster-bootstrap 95% interval and cluster sign-flip
    p-value (two-sided)."""
    key = ["window", "day"]
    m = a[[*key, metric]].merge(b[[*key, metric]], on=key, suffixes=("_a", "_b"))
    if m.empty:
        raise ValueError("no matched days")
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    m["c"] = clusters(m)
    g = m.groupby("c")["d"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), size=(reps, len(g)))
    boot = s[pick].sum(axis=1) / n[pick].sum(axis=1)
    obs = s.sum() / n.sum()
    return {"diff": float(obs), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "p": sign_flip_p(s / n.sum(), obs, rng, reps),
            "p_floor": 2.0 / 2 ** len(g), "days": int(n.sum()), "clusters": len(g)}  # fmt: skip


def sign_flip_p(contrib: np.ndarray, obs: float, rng: np.random.Generator, reps: int) -> float:
    """Two-sided cluster sign-flip p over per-cluster contributions to the mean. G clusters have
    only 2^G sign patterns and the observed one and its mirror always count, so p >= 2/2^G.
    Exact when 2^G <= reps; otherwise random flips, floored at 2/2^G so sampling noise cannot
    report a p the test cannot give."""
    g = len(contrib)
    # tolerance relative to the costs: an absolute one is below rounding error at 1e5
    cut = abs(obs) - 1e-12 * np.abs(contrib).sum()
    if 2**g <= reps:
        signs = 1.0 - 2.0 * ((np.arange(2**g)[:, None] >> np.arange(g)) & 1)
        return float(np.mean(np.abs(signs @ contrib) >= cut))
    flips = rng.choice([-1.0, 1.0], size=(reps, g)) @ contrib
    return float(max((1 + np.sum(np.abs(flips) >= cut)) / (reps + 1), 2.0 / 2**g))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def pareto_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points not dominated when both coordinates are to be minimised."""
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        better = (x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))
        keep[i] = not better.any()
    return keep


def analyse(rows: pd.DataFrame, hourly: pd.DataFrame, seed: int) -> dict[str, Any]:
    # the stress-day-only policy joins the base comparison on its own days (paired by day)
    rows = _day_labels(rows.replace({"experiment": {"base_mp_stochastic": "base"}}))
    base = rows[rows["experiment"] == "base"]
    by = {p: part for p, part in base.groupby("policy")}
    out: dict[str, Any] = {}

    g = rows.groupby(["experiment", "policy"])
    out["summary"] = g[METRICS].mean().join(g.size().rename("days")).reset_index()
    # every policy on the same (stress) days, including the one simulated only there
    on_stress = base.merge(_stress_days(rows), on=["window", "day"])
    sg = on_stress.groupby("policy")
    out["stress_summary"] = sg[METRICS].mean().join(sg.size().rename("days")).reset_index()
    ref = base[base["policy"] == REFERENCE]
    out["coverage"] = {"days": len(ref), "windows": int(ref["window"].nunique()),
                       "stress_days": len(_stress_days(rows))}  # fmt: skip

    pairs = []
    for pol, part in by.items():
        for metric in METRICS:
            if pol != REFERENCE and part[metric].notna().all():
                pairs.append(
                    {"policy": pol, "metric": metric, **paired(part, by[REFERENCE], metric, seed)}
                )
    out["pairs"] = pd.DataFrame(pairs)

    hyp: list[dict[str, Any]] = [
        {"id": h, "a": a, "b": b, **paired(by[a], by[b], PRIMARY, seed)} for h, a, b in HYPOTHESES
    ]
    for h, adj in zip(hyp, holm([h["p"] for h in hyp]), strict=True):
        h["p_holm"] = adj
    out["hypotheses"] = pd.DataFrame(hyp)

    slices = []
    for col in ("window", "day_type", "demand_regime"):
        for val, part in base.groupby(col):
            ref = part[part["policy"] == REFERENCE]
            for pol, pp in part.groupby("policy"):
                if pol != REFERENCE:
                    slices.append({"slice": col, "value": val, "policy": pol,
                                   "mean_total_cost": float(pp[PRIMARY].mean()),
                                   **paired(pp, ref, PRIMARY, seed, reps=1999)})  # fmt: skip
    out["slices"] = pd.DataFrame(slices)

    stress = []
    for label, part in rows[rows["experiment"] != "base"].groupby("experiment"):
        if not str(label).startswith("shock="):
            continue
        ref = part[part["policy"] == REFERENCE]
        for pol, pp in part.groupby("policy"):
            if pol != REFERENCE:
                stress.append(
                    {
                        "experiment": label,
                        "policy": pol,
                        **paired(pp, ref, PRIMARY, seed, reps=1999),
                    }
                )
    out["shocks"] = pd.DataFrame(stress)

    ladder = [("seasonal_naive", "Seasonal naive"), ("median_4wk", "4-week median"),
              ("lgb_point", "LightGBM"), ("oracle_hindsight", "Realised demand (hindsight)")]  # fmt: skip
    lad = []
    for pol, label in ladder:
        cost = paired(by[pol], by[REFERENCE], PRIMARY, seed, reps=1999)
        lad.append({"policy": pol, "label": label, "forecast_mae": float(by[pol]["forecast_mae"].mean()),
                    "total_cost": float(by[pol][PRIMARY].mean()), "unmet_rate": float(by[pol]["unmet_rate"].mean()),
                    "cost_diff_vs_lgb_point": cost["diff"], "ci_low": cost["ci_low"], "ci_high": cost["ci_high"]})  # fmt: skip
    out["ladder"] = pd.DataFrame(lad)
    out["accuracy_link"] = _accuracy_link(by["lgb_point"], by["median_4wk"], seed)

    out["pareto"] = _pareto(rows, hourly)
    out["decision"] = decide(base, out["pairs"])
    return out


def _accuracy_link(a: pd.DataFrame, b: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Across days: does a larger MAE gain (LightGBM vs median) come with a larger cost gain?
    Spearman correlation with a cluster-bootstrap interval."""
    key = ["window", "day"]
    m = a[[*key, "forecast_mae", PRIMARY]].merge(b[[*key, "forecast_mae", PRIMARY]], on=key)
    dm = (m["forecast_mae_x"] - m["forecast_mae_y"]).to_numpy()
    dc = (m[f"{PRIMARY}_x"] - m[f"{PRIMARY}_y"]).to_numpy()
    rho = float(pd.Series(dm).corr(pd.Series(dc), method="spearman"))
    cl = clusters(m).to_numpy()
    groups = [np.flatnonzero(cl == c) for c in np.unique(cl)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(1999):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots.append(pd.Series(dm[idx]).corr(pd.Series(dc[idx]), method="spearman"))
    return {"spearman": rho, "ci_low": float(np.nanquantile(boots, 0.025)),
            "ci_high": float(np.nanquantile(boots, 0.975)), "days": len(m),
            "share_days_mae_better": float(np.mean(dm < 0)), "share_days_cost_better": float(np.mean(dc < 0))}  # fmt: skip


def _stress_days(rows: pd.DataFrame) -> pd.DataFrame:
    """Days simulated outside the base experiment: the first days of the stress windows."""
    return rows[rows["experiment"] != "base"][["window", "day"]].drop_duplicates()


def _pareto(rows: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Three frontiers on the stress days; the base point comes from the base run on them."""
    base = rows[rows["experiment"] == "base"].merge(_stress_days(rows), on=["window", "day"])
    out = []
    sweeps = [("pareto_w=", "plan_cost", "unmet_rate", "repositioning_cost"),
              ("pareto_lam=", "lam", "hourly_unmet_mean", "hourly_unmet_p95"),
              ("pareto_rho=", "rho", "unmet_rate", "low_volume_unserved")]  # fmt: skip
    for prefix, param, xm, ym in sweeps:
        exps = rows[rows["experiment"].str.startswith(prefix)]
        if prefix == "pareto_rho=":
            exps = pd.concat([exps, rows[rows["experiment"].str.startswith("rho=")]])
        part = pd.concat([exps, base[base["policy"].isin(exps["policy"].unique())]])
        part = part.assign(
            value=part[param].fillna(part["cost"]) if param == "plan_cost" else part[param]
        )
        for (pol, val), pp in part.groupby(["policy", "value"]):
            h = hourly.merge(
                pp[["experiment", "window", "day", "policy"]],
                on=["experiment", "window", "day", "policy"],
            )
            out.append({"frontier": param, "policy": pol, "value": float(str(val)),
                        "unmet_rate": float(pp["unmet_rate"].mean()),
                        "repositioning_cost": float(pp["repositioning_cost"].mean()),
                        "low_volume_unserved": float(1 - pp["low_volume_service_rate"].mean()),
                        "hourly_unmet_mean": float(h["unmet"].mean()),
                        "hourly_unmet_p95": float(h["unmet"].quantile(0.95)), "x": xm, "y": ym})  # fmt: skip
    df = pd.DataFrame(out)
    df["nondominated"] = False
    for _, part in df.groupby(["frontier", "policy"]):
        x, y = part[part["x"].iloc[0]].to_numpy(), part[part["y"].iloc[0]].to_numpy()
        df.loc[part.index, "nondominated"] = pareto_mask(x, y)
    return df


def decide(base: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, Any]:
    """ADR-0017 rule, on paired differences (policies may cover different days): the non-oracle
    policy with the lowest cost relative to `lgb_point`, among those solving in < 60 s per hour;
    `lgb_point` if that difference is not below zero, its interval contains zero, or its
    sign-flip p-value exceeds 0.05 / (number of eligible candidates): the cheapest of K is
    picked after looking, so it is tested at the Bonferroni level (ADR-0017 amendment 4)."""
    speed = base.groupby("policy")["solve_seconds_mean"].mean()
    cost = pairs[pairs["metric"] == PRIMARY].set_index("policy")
    ok = cost[(~cost.index.isin(phase5.ORACLES)) & (speed.reindex(cost.index) < MAX_SOLVE_SECONDS)]
    best, reason = REFERENCE, "no policy had a lower paired cost than lgb_point"
    if len(ok) and ok["diff"].min() < 0:
        cand = str(ok["diff"].idxmin())
        level = 0.05 / len(ok)
        if ok["ci_high"].to_dict()[cand] >= 0:
            reason = f"{cand} had the lowest paired cost but its interval against lgb_point contains zero"
        elif ok["p"].to_dict()[cand] > level:
            reason = (f"{cand} had the lowest paired cost but p = {ok['p'].to_dict()[cand]:.4g} exceeds the "
                      f"Bonferroni level {level:.4g} over {len(ok)} candidates")  # fmt: skip
        else:
            best, reason = (
                cand,
                f"lowest paired simulated cost vs lgb_point, interval below zero, p <= {level:.4g}",
            )
    return {
        "adopted_policy": best,
        "reason": reason,
        "candidates": len(ok),
        "paired_cost_vs_lgb_point": ok[["diff", "ci_low", "ci_high", "p", "days"]]
        .round(4)
        .to_dict("index"),
        "excluded_slow": sorted(set(speed.index[speed >= MAX_SOLVE_SECONDS]) - set(phase5.ORACLES)),
    }


# ---------------------------------------------------------------- report


def _figures(res: dict[str, Any], d: Path) -> list[str]:
    files = []
    lad = res["ladder"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, r in lad.reset_index(drop=True).iterrows():
        ax.errorbar(r["forecast_mae"], r["total_cost"], fmt="o", color=SERIES[int(i)], markersize=8)
        ax.annotate(r["label"], (r["forecast_mae"], r["total_cost"]), textcoords="offset points",
                    xytext=(8, 4), fontsize=9, color=TEXT2)  # fmt: skip
    ax.set_xlabel("First-hour forecast MAE (trips per zone-hour)")
    ax.set_ylabel("Mean simulated cost per day (abstract units)")
    ax.set_title("Forecast accuracy vs simulated cost (point-forecast LP)")
    ax.grid(color=GRID)
    files.append(save_figure(fig, d / "accuracy_vs_cost.png", "SIMULATED, Phase 5 base, 2025").name)

    pairs = res["pairs"]
    p = pairs[pairs["metric"] == PRIMARY].sort_values("diff")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(p) + 1.2))
    y = np.arange(len(p))
    ax.errorbar(p["diff"], y, xerr=[p["diff"] - p["ci_low"], p["ci_high"] - p["diff"]], fmt="o",
                color=SERIES[0], capsize=3)  # fmt: skip
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(y, p["policy"])
    ax.set_xlabel("Daily simulated cost minus lgb_point (95% cluster-bootstrap interval)")
    ax.grid(color=GRID, axis="x")
    files.append(save_figure(fig, d / "paired_cost.png", "SIMULATED, Phase 5 base, 2025").name)

    pf = res["pareto"]
    w = pf[pf["frontier"] == "plan_cost"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (pol, part) in enumerate(w.groupby("policy")):
        part = part.sort_values("value")
        ax.plot(
            part["repositioning_cost"],
            part["unmet_rate"] * 100,
            "-o",
            color=SERIES[i],
            label=pol,
            lw=2,
        )
    ax.set_xlabel("Repositioning cost per day (scored at the base price)")
    ax.set_ylabel("Unmet demand (%)")
    ax.set_title("Trade-off as the planning weight on repositioning varies")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID)
    files.append(
        save_figure(fig, d / "pareto_repositioning.png", "SIMULATED, Phase 5 stress days").name
    )
    return files


def _md(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    t = df[cols].copy()
    for c in t.select_dtypes("number"):
        t[c] = t[c].map(lambda v: f"{v:.{digits}g}" if abs(v) < 1e4 else f"{v:,.0f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy())


def write_report(settings: Settings, res: dict[str, Any], figs: list[str]) -> Path:
    s = res["summary"]
    b = s[s["experiment"] == "base"]
    base = b[b["days"] == b["days"].max()].sort_values("total_cost")  # policies on every base day
    partial = sorted(set(b["policy"]) - set(base["policy"]))
    stress = res["stress_summary"].sort_values("total_cost")
    cov = res["coverage"]
    link = res["accuracy_link"]
    dec = res["decision"]
    text = f"""# Phase 5: forecast-driven fleet allocation (SIMULATED)

> {NOTE} Protocol: docs/adr/0017-phase5-forecast-driven-fleet-allocation.md. The two
> `oracle_hindsight*` rows know realised demand: hindsight benchmarks, never policies.

## Base case: {cov["days"]} days in {cov["windows"]} windows
Means over every base day. Daily solve seconds are per planned hour, LP build included.
{_md(base, TABLE)}

## Stress days: every policy on the same {cov["stress_days"]} days
Simulated only on these days: {", ".join(partial) or "none"} (ADR-0017 amendment 1). Compare
it with this table, never with the base table above.
{_md(stress, TABLE)}

## Pre-registered hypotheses (daily total cost, a - b; Holm over H1-H7)
Cluster sign-flip p-values, exact when every sign pattern can be enumerated. `p_floor` = 2/2^clusters
is the smallest p the test can give: a hypothesis whose floor exceeds its level cannot be rejected
whatever the data show.
{
        _md(
            res["hypotheses"],
            [
                "id",
                "a",
                "b",
                "diff",
                "ci_low",
                "ci_high",
                "p",
                "p_floor",
                "p_holm",
                "days",
                "clusters",
            ],
        )
    }

## Does forecast accuracy carry over to operations?
{
        _md(
            res["ladder"],
            [
                "label",
                "forecast_mae",
                "total_cost",
                "unmet_rate",
                "cost_diff_vs_lgb_point",
                "ci_low",
                "ci_high",
            ],
        )
    }

Across days, the LightGBM-minus-median MAE difference and cost difference have Spearman
correlation {link["spearman"]:.2f} (95% interval {link["ci_low"]:.2f} to {link["ci_high"]:.2f},
{link["days"]} days). LightGBM had the lower MAE on {link["share_days_mae_better"]:.0%} of days and
the lower simulated cost on {link["share_days_cost_better"]:.0%}.

![accuracy]({figs[0]})

## Paired differences against lgb_point (all metrics)
![paired]({figs[1]})

{_md(res["pairs"], ["policy", "metric", "diff", "ci_low", "ci_high", "p", "days"])}

## By window, day type and demand tercile (total cost vs lgb_point)
{
        _md(
            res["slices"],
            ["slice", "value", "policy", "mean_total_cost", "diff", "ci_low", "ci_high", "days"],
        )
    }

## Demand shocks unknown to the policies (first 7 days of 3 windows)
{_md(res["shocks"], ["experiment", "policy", "diff", "ci_low", "ci_high", "days"])}

## Sensitivity (means on the stress days)
{
        _md(
            s[s["experiment"] != "base"],
            [
                "experiment",
                "policy",
                "total_cost",
                "unmet_rate",
                "repositioning_cost",
                "low_volume_service_rate",
                "solve_seconds_mean",
            ],
        )
    }

## Pareto frontiers
![pareto]({figs[2]})

{
        _md(
            res["pareto"],
            [
                "frontier",
                "policy",
                "value",
                "unmet_rate",
                "repositioning_cost",
                "low_volume_unserved",
                "hourly_unmet_mean",
                "hourly_unmet_p95",
                "nondominated",
            ],
        )
    }

## Adoption rule
Adopted for the holdout extension: **{dec["adopted_policy"]}** ({dec["reason"]}).
Excluded as too slow (> {MAX_SOLVE_SECONDS:.0f} s per hour): {
        ", ".join(dec["excluded_slow"]) or "none"
    }.

## What this does not show
- Real wait times, savings or revenue: supply, costs and capacities are assumptions; demand is
  completed trips, which hides demand lost to shortages.
- Fluid vehicles and a fixed OD flow; no matching, driver choice or traffic-dependent travel.
- Intervals treat window-weeks as independent; windows in one year share a model family.
"""
    path = out_dir(settings) / "phase5_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def run_analysis(settings: Settings) -> dict[str, Any]:
    run_info = run_metadata(settings)
    rows, hourly = phase5.load_results(settings)
    res = analyse(rows, hourly, settings.seed)
    d = out_dir(settings)
    for name in (
        "summary",
        "stress_summary",
        "pairs",
        "hypotheses",
        "slices",
        "shocks",
        "ladder",
        "pareto",
    ):
        res[name].to_csv(d / f"{name}.csv", index=False)
    rows.to_csv(d / "policy_days.csv", index=False)
    summary = {"provenance": "synthetic", "note": NOTE, "decision": res["decision"],
               "accuracy_link": res["accuracy_link"], "run": run_info}  # fmt: skip
    write_json(d / "phase5_summary.json", summary)
    write_report(settings, res, _figures(res, d))
    log("phase5.analysed", adopted=res["decision"]["adopted_policy"])
    return summary
