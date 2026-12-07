"""Figures and results tables for the fleet simulation. Everything here is labeled SIMULATED."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from metropulse.charts import SEQ, SERIES, TEXT, save_figure
from metropulse.config import Settings
from metropulse.report import md_table

NAMES = {"static_historical": "Static historical", "proportional": "Proportional to forecast",
         "point_forecast_opt": "Point-forecast LP", "uncertainty_aware_opt": "Scenario LP (uncertainty-aware)",
         "oracle_hindsight": "Oracle (hindsight benchmark, unattainable)"}  # fmt: skip
ORDER = list(NAMES)
# The two LP policies sit close together on the tradeoff chart; push their labels apart.
LABEL_OFFSETS = {
    "uncertainty_aware_opt": (0, -14, "center"),
    "point_forecast_opt": (8, 10, "left"),
}
SRC = "SIMULATED scenario on historical NYC TLC demand patterns; not observed outcomes. MetroPulse."
BOROUGHS = ["manhattan", "brooklyn", "queens", "bronx", "staten_island"]
SENS = {"fleet_mult": ("Fleet size (x vehicles for the mean hour)", "fleet_multiplier"),
        "cost": ("Repositioning cost per minute (abstract units)", "cost_per_minute"),
        "rho": ("Minimum-service ratio for low-volume zones", "min_service_ratio"),
        "shock": ("Demand shock (realized / historical)", "demand_shock")}  # fmt: skip


def _stats(ints: pd.DataFrame, exp: str, metric: str) -> dict[str, dict[str, float]]:
    """policy -> {mean, ci_low, ci_high} as plain floats."""
    part = ints[(ints["experiment"] == exp) & (ints["metric"] == metric)]
    return {str(r["policy"]): {k: float(r[k]) for k in ("mean", "ci_low", "ci_high")}
            for r in part.to_dict("records")}  # fmt: skip


def tradeoff(ints: pd.DataFrame, path: Path) -> Path:
    u, c = _stats(ints, "base", "unmet_rate"), _stats(ints, "base", "repositioning_cost")
    fig, ax = plt.subplots(figsize=(9, 5))
    for pol in ORDER:
        hollow = pol == "oracle_hindsight"
        ax.errorbar(c[pol]["mean"], 100 * u[pol]["mean"],
                    xerr=[[c[pol]["mean"] - c[pol]["ci_low"]], [c[pol]["ci_high"] - c[pol]["mean"]]],
                    yerr=[[100 * (u[pol]["mean"] - u[pol]["ci_low"])], [100 * (u[pol]["ci_high"] - u[pol]["mean"])]],
                    fmt="o", ms=9, color=SERIES[0], mfc="white" if hollow else SERIES[0], elinewidth=1.4, capsize=0)  # fmt: skip
        dx, dy, ha = LABEL_OFFSETS.get(pol, (8, 6, "left"))
        label = NAMES[pol].replace(" (uncertainty-aware)", "\n(uncertainty-aware)")  # narrower
        ax.annotate(label, (c[pol]["mean"], 100 * u[pol]["mean"]), xytext=(dx, dy), ha=ha, va="top" if dy < 0 else "baseline",
                    textcoords="offset points", color=TEXT, fontsize=9)  # fmt: skip
    ax.set_xlabel("Repositioning cost per simulated day (abstract units)")
    ax.set_ylabel("Unmet demand (% of trips)")
    ax.set_title(
        "Simulated tradeoff: unmet demand vs repositioning cost (base case, 95% intervals over days)"
    )
    return save_figure(fig, path, SRC + " Hollow marker = hindsight oracle.")


def sensitivity(
    ints: pd.DataFrame, key: str, metric: str, ylabel: str, path: Path, base_value: float
) -> Path:
    xlabel, _ = SENS[key]
    exps = [e for e in ints["experiment"].unique() if e.startswith(f"{key}=")]
    pts = [(float(e.split("=")[1]), e) for e in exps] + [(base_value, "base_sensitivity_days")]
    pts.sort()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, pol in enumerate(ORDER):
        xs = [v for v, _ in pts]
        ys = [_stats(ints, e, metric)[pol]["mean"] for _, e in pts]
        lo = [_stats(ints, e, metric)[pol]["ci_low"] for _, e in pts]
        hi = [_stats(ints, e, metric)[pol]["ci_high"] for _, e in pts]
        scale = 100 if "rate" in metric else 1
        ls = "--" if pol == "oracle_hindsight" else "-"
        ax.plot(
            xs, [scale * y for y in ys], color=SERIES[i], ls=ls, marker="o", ms=5, label=NAMES[pol]
        )
        ax.fill_between(
            xs, [scale * v for v in lo], [scale * v for v in hi], color=SERIES[i], alpha=0.12, lw=0
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Sensitivity: {ylabel.lower()} vs {xlabel.split(' (')[0].lower()}")
    ax.legend(fontsize=8.5, loc="best")
    return save_figure(fig, path, SRC + " Bands: 95% intervals over simulated days.")


def borough_heatmap(ints: pd.DataFrame, path: Path) -> Path:
    vals = np.array([[_stats(ints, "base", f"service_rate_{b}")[p]["mean"] if
                      f"service_rate_{b}" in set(ints["metric"]) else np.nan for b in BOROUGHS] for p in ORDER])  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 3.6))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    ax.imshow(
        100 * vals,
        cmap=cmap,
        aspect="auto",
        vmin=100 * (float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0),
        vmax=100,
    )
    lo = float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0
    for (i, j), v in np.ndenumerate(vals):
        dark = bool(np.isfinite(v) and (v - lo) / max(1 - lo, 1e-9) > 0.6)
        ax.text(j, i, f"{100 * v:.1f}" if np.isfinite(v) else "n/a", ha="center", va="center",
                fontsize=9, color="white" if dark else TEXT)  # fmt: skip
    ax.set_xticks(range(len(BOROUGHS)), [b.replace("_", " ").title() for b in BOROUGHS])
    ax.set_yticks(range(len(ORDER)), [NAMES[p] for p in ORDER])
    ax.grid(False)
    ax.set_title("Simulated share of demand served (%) by borough, base case")
    return save_figure(fig, path, SRC)


def write_fleet_report(settings: Settings, ints: pd.DataFrame,
                       diag: pd.DataFrame, meta: dict[str, Any]) -> Path:  # fmt: skip
    out = Path(settings.paths.reports_dir) / "generated" / "synthetic" / settings.profile / "fleet"
    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    opt = settings.optimization
    if opt is None:
        raise ValueError("profile has no optimization section")
    tradeoff(ints, fig / "tradeoff_unmet_vs_cost.png")
    borough_heatmap(ints, fig / "borough_service.png")
    if "base_sensitivity_days" in set(ints["experiment"]):
        base = {"fleet_mult": opt.fleet_multiplier, "cost": opt.reposition_cost_per_minute,
                "rho": opt.min_service_ratio, "shock": 1.0}  # fmt: skip
        for key in SENS:
            sensitivity(
                ints,
                key,
                "unmet_rate",
                "Unmet demand (%)",
                fig / f"sens_{key}_unmet.png",
                base[key],
            )
        sensitivity(ints, "rho", "low_volume_service_rate", "Low-volume zone service (%)",
                    fig / "sens_rho_low_volume_service.png", base["rho"])  # fmt: skip
        sensitivity(ints, "cost", "repositioning_cost", "Repositioning cost per day",
                    fig / "sens_cost_repositioning_cost.png", base["cost"])  # fmt: skip

    def table(exp: str, metrics: list[str]) -> pd.DataFrame:
        part = ints[(ints["experiment"] == exp) & ints["metric"].isin(metrics)]
        cell = part.apply(
            lambda r: f"{r['mean']:.4g} [{r['ci_low']:.4g}, {r['ci_high']:.4g}]", axis=1
        )
        return (
            part.assign(cell=cell)
            .pivot(index="policy", columns="metric", values="cell")
            .reindex(ORDER)
            .reset_index()
        )

    def diffs(exp: str, metrics: list[str]) -> pd.DataFrame:
        part = ints[(ints["experiment"] == exp) & ints["metric"].isin(metrics)]
        cell = part.apply(
            lambda r: (
                f"{r['diff_vs_point_forecast_opt']:+.4g} [{r['diff_ci_low']:+.4g}, {r['diff_ci_high']:+.4g}]"
            ),
            axis=1,
        )
        return (
            part.assign(cell=cell)
            .pivot(index="policy", columns="metric", values="cell")
            .reindex(ORDER)
            .reset_index()
        )

    core = ["unmet_rate", "utilization", "repositioning_cost", "borough_disparity",
            "low_volume_service_rate", "min_service_violations", "solver_seconds"]  # fmt: skip
    lines = [
        f"# Fleet allocation simulation: profile `{settings.profile}`",
        "",
        "> **SIMULATED.** Supply, costs and capacities are assumptions; demand is historical completed",
        "> trips (a lower bound on true demand). These numbers are not real NYC wait times, savings, or",
        f"> causal effects. {meta['oracle']}.",
        "",
        "## Assumptions (config `optimization:`)", md_table(pd.DataFrame([meta["assumptions"]]).T.reset_index().set_axis(["assumption", "value"], axis=1)),
        "## Derived from historical aggregates", md_table(pd.DataFrame([meta["derived"]]).T.reset_index().set_axis(["quantity", "value"], axis=1)),
        f"## Base case ({len(meta['derived']['eval_days'])} simulated days): mean [95% bootstrap interval over days]",
        md_table(table("base", core)),
        "### Paired difference vs point-forecast LP (same days, same demand)",
        md_table(diffs("base", core)),
        "### Service rate by borough",
        md_table(table("base", [f"service_rate_{b}" for b in BOROUGHS])),
        "## Solver diagnostics", md_table(diag),
        "## Sensitivity (one factor at a time, first sensitivity_days days)",
    ]  # fmt: skip
    for exp in sorted(e for e in ints["experiment"].unique() if e not in ("base",)):
        lines += [
            f"### {exp}",
            md_table(
                table(
                    exp,
                    [
                        "unmet_rate",
                        "repositioning_cost",
                        "low_volume_service_rate",
                        "borough_disparity",
                    ],
                )
            ),
        ]
    lines += ["## Figures", *[f"- figures/{p.name}" for p in sorted(fig.glob("*.png"))]]
    path = out / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "policy_names.json").write_text(json.dumps(NAMES, indent=2), encoding="utf-8")
    return path
