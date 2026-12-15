"""Phase 3 standalone report (ADR-0015): figures and a Markdown report generated from the
analysis outputs. Every number comes from phase3_results.json or the CSVs beside it. The only
hand-written prose that depends on results is docs/policy/interpretation.md, written after the
results existed and included verbatim (the report says so)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import date2num

from metropulse.charts import GRID, SERIES, TEXT, TEXT2, save_figure
from metropulse.config import Settings
from metropulse.policy import ANNOUNCED, MAIN, POLICY_START, Study
from metropulse.policy_analysis import out_dir

ROOT = Path(__file__).resolve().parents[2]
CHECK_LABELS = {
    "anticipation_window_dropped": "Announcement window (14 Nov 2024 - 4 Jan 2025) dropped",
    "placebo_date_2024_01_07": "Placebo date: 7 Jan 2024 (2023-24 data only)",
    "placebo_geography_downtown_brooklyn": "Placebo geography: Downtown Brooklyn treated",
    "spillover_manhattan_north": "Spillover: Manhattan above 60th St vs control",
    "spillover_airports": "Spillover: JFK and LaGuardia pickups vs control",
    "controls_without_river_adjacent": "Controls without zones across the river",
    "weekends_only": "Weekends only",
    "weekdays_only": "Weekdays only",
    "overnight_0_5h": "Overnight pickups (0-5 h) only",
    "levels": "Outcome in trips (levels), not logs",
    "january_dropped": "Januaries dropped",
    "weekly_aggregation": "Weekly instead of daily data",
    "volume_weighted": "Zones weighted by pre-period volume",
    "controls_without_bronx": "Controls without the Bronx",
    "controls_without_brooklyn": "Controls without Brooklyn",
    "controls_without_queens": "Controls without Queens",
    "controls_without_staten_island": "Controls without Staten Island",
}


def _pct(x: float) -> str:
    return f"{np.expm1(x) * 100:+.1f}%"


def _ci_pct(r: dict[str, Any]) -> str:
    return f"{_pct(r['coef'])} (95% CI {_pct(r['ci_low'])} to {_pct(r['ci_high'])})"


def _p(x: float) -> str:
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def _policy_lines(ax: Axes) -> None:
    a = float(date2num(ANNOUNCED))  # type: ignore[no-untyped-call]
    s = float(date2num(POLICY_START))  # type: ignore[no-untyped-call]
    ax.axvspan(a, s, color=GRID, alpha=0.8, lw=0, label="Announcement to start")
    ax.axvline(s, color=TEXT, lw=1, ls="--")


def figures(settings: Settings, study: Study = MAIN) -> dict[str, Path]:
    source = (
        "Source: NYC TLC High Volume FHV trip records (completed trips), 2023-01 to "
        f"{study.end_month}; MetroPulse Phase 3."
    )
    d = out_dir(settings, study)
    fig_dir = d / "figures"
    fig_dir.mkdir(exist_ok=True)
    paths: dict[str, Path] = {}

    wk = pd.read_csv(d / "weekly_groups.csv", parse_dates=["week"], index_col="week")
    idx = wk / wk[pd.DatetimeIndex(wk.index).year == 2023].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(
        idx.index, idx["toll_zone"], color=SERIES[0], lw=1.6, label="Toll-zone pickups (treated)"
    )
    ax.plot(
        idx.index, idx["control"], color=SERIES[1], lw=1.6, label="Outer-borough trips (control)"
    )
    _policy_lines(ax)
    ax.set_title("Weekly completed trips, indexed to the 2023 average (= 100)")
    ax.set_ylabel("Index")
    ax.legend(loc="lower left", ncols=3, fontsize=8.5)
    paths["trends"] = save_figure(
        fig, fig_dir / "weekly_trends.png", source + " Descriptive, unadjusted."
    )

    ev = pd.read_csv(d / "event_study.csv", index_col=0)
    ev["month"] = pd.PeriodIndex(ev.index.str[2:], freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    series = [
        (2023, SERIES[2], "2023 vs 2024: placebo (no policy)"),
        (2025, SERIES[0], "2025 vs 2024: policy year"),
    ]
    if study.year > 2025:
        series.append((study.year, SERIES[3], f"{study.year} vs 2024: second policy year"))
    for (year, color, label), shift in zip(series, (-0.12, 0.12, 0.36), strict=False):
        e = ev[ev["month"].dt.year == year]
        x = e["month"].dt.month
        ax.errorbar(x + shift, np.expm1(e["coef"]) * 100,
                    yerr=[(np.expm1(e["coef"]) - np.expm1(e["ci_low"])) * 100, (np.expm1(e["ci_high"]) - np.expm1(e["coef"])) * 100],
                    fmt="o", color=color, ms=5, capsize=2, lw=1.4, label=label)  # fmt: skip
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(
        range(1, 13),
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    )
    ax.set_title("Event study: toll-zone vs control, same month of 2024 = 0")
    ax.set_ylabel("Difference (%)")
    ax.legend(loc="lower left" if study == MAIN else "lower right", fontsize=8.5)
    paths["event"] = save_figure(
        fig, fig_dir / "event_study.png", source + " 95% intervals clustered by zone."
    )

    sc = pd.read_csv(d / "synth_paths.csv", index_col=0, parse_dates=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    a1.plot(
        sc.index, np.exp(sc["actual"]) / 1e3, color=SERIES[0], lw=1.6, label="Toll zone, actual"
    )
    a1.plot(
        sc.index,
        np.exp(sc["actual"] - sc["gap"]) / 1e3,
        color=SERIES[1],
        lw=1.6,
        ls="-",
        label="Synthetic toll zone",
    )
    _policy_lines(a1)
    a1.set_title("Synthetic control: weekly trips")
    a1.set_ylabel("Trips per week (thousands)")
    a1.legend(loc="lower left", fontsize=8.5)
    ratios = pd.read_csv(d / "synth_placebo_ratios.csv", index_col=0)["rmspe_ratio"]
    res = json.loads((d / "phase3_results.json").read_text("utf-8"))
    a2.hist(ratios, bins=30, color=SERIES[1], alpha=0.8, label="Placebo (each control zone)")
    a2.axvline(res["synthetic_control"]["rmspe_ratio"], color=SERIES[0], lw=2, label="Toll zone")
    a2.set_title("Post/pre fit error ratio")
    a2.set_xlabel("RMSPE ratio")
    a2.legend(fontsize=8)
    paths["synth"] = save_figure(fig, fig_dir / "synthetic_control.png", source)

    rows = [("Primary DiD", res["primary"])] + [(CHECK_LABELS.get(k, k), v) for k, v in res["checks"].items()
                                                  if "error" not in v and k != "levels"]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rows) + 1.2))
    for i, (label, r) in enumerate(reversed(rows)):
        c = (
            SERIES[0]
            if label == "Primary DiD"
            else (SERIES[3] if "Placebo" in label or "Spillover" in label else SERIES[2])
        )
        ax.errorbar(np.expm1(r["coef"]) * 100, i, xerr=[[(np.expm1(r["coef"]) - np.expm1(r["ci_low"])) * 100],
                                                         [(np.expm1(r["ci_high"]) - np.expm1(r["coef"])) * 100]],
                    fmt="o", color=c, ms=4.5, capsize=2, lw=1.3)  # fmt: skip
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_title("Primary estimate, placebos and robustness checks")
    ax.set_xlabel("Estimated change in daily trips (%), 95% CI")
    paths["forest"] = save_figure(
        fig, fig_dir / "robustness.png", source + " Zone-clustered intervals."
    )

    boro = pd.read_csv(d / "monthly_pickups_by_borough.csv", index_col="month")
    share = boro.div(boro.sum(axis=1), axis=0) * 100
    share.index = pd.PeriodIndex(share.index, freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, b in enumerate(["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]):
        if b in share:
            ax.plot(share.index, share[b], color=SERIES[i], lw=1.6, label=b)
    _policy_lines(ax)
    ax.set_title("Share of pickups by borough (%)")
    ax.set_ylabel("%")
    ax.legend(ncols=5, fontsize=8.5, loc="upper left")
    paths["boroughs"] = save_figure(fig, fig_dir / "borough_shares.png", source + " Descriptive.")

    sp = pd.read_csv(d / "mta_monthly_speeds.csv", index_col=0, parse_dates=True)
    sp = sp[sp.index >= pd.Timestamp("2023-01-01")]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, z in enumerate(["CBD", "CBD Adjacent", "Greater NYC"]):
        if z in sp:
            ax.plot(sp.index, sp[z], color=SERIES[i], lw=1.6, marker="o", ms=3, label=z)
    _policy_lines(ax)
    ax.set_title("MTA-published average taxi and FHV speeds (mph), independent of this study")
    ax.set_ylabel("mph")
    ax.legend(ncols=3, fontsize=8.5)
    paths["speeds"] = save_figure(
        fig, fig_dir / "mta_speeds.png", "Source: MTA, data.ny.gov 6p29-6xqn. Descriptive."
    )
    return paths


def _persistence_lines(res: dict[str, Any]) -> list[str]:
    if "persistence" not in res:
        return []
    r = res["persistence"]
    years = [k for k in r if k.isdigit()]
    return [
        "- **Did the gap persist?** Mean gap to the same months of 2024 (January to October): "
        + "; ".join(f"{y} {_ci_pct(r[y])}" for y in years)
        + f". Change from 2025 to {years[-1]}: {_ci_pct(r['change'])}."
    ]


def write_report(settings: Settings, study: Study = MAIN) -> Path:
    d = out_dir(settings, study)
    extension, year = study != MAIN, study.year
    end = str(study.end.date())
    res = json.loads((d / "phase3_results.json").read_text("utf-8"))
    paths = figures(settings, study)
    rel = {k: p.relative_to(d).as_posix() for k, p in paths.items()}
    prim, pt, sc, its, dr = (
        res["primary"],
        res["parallel_trends"],
        res["synthetic_control"],
        res["its"],
        res["dr_did"],
    )
    verdict = res["language"]
    fee = pd.read_csv(d / f"charge_by_od_class_{year}.csv")
    yoy = pd.read_csv(d / "yoy_by_flow_class.csv")
    interp = (
        ROOT / "docs" / "policy" / ("interpretation_2026.md" if extension else "interpretation.md")
    )
    label = verdict["label"]
    lines = [
        "# Congestion pricing and ride-hail activity in New York City"
        + (f": extension to {study.end_month}" if extension else ""),
        "",
        "*MetroPulse Phase 3 policy analysis. Pre-registered plan: "
        "[ADR-0015](../../../../../docs/adr/0015-phase3-congestion-pricing-causal-protocol.md). "
        f"Generated from `phase3_results.json` (commit `{res['run'].get('commit', '')[:7]}`).*",
        "",
        *(
            [
                "**This is the pre-registered 2026 extension, reported separately from the 2025 study "
                "([phase3_report.md](../phase3/phase3_report.md)).** Same plan, ten more months; the choices the longer "
                "period needed were fixed before any 2026 estimate (ADR-0015 amendment 13). The 2025 results are unchanged.",
                "",
            ]
            if extension
            else []
        ),
        "## Summary",
        "",
        f"- **Status of the headline estimate: {label}.** "
        + (
            "All five pre-registered conditions for causal language hold."
            if not verdict["failed"]
            else "Conditions not met: " + ", ".join(f"`{c}`" for c in verdict["failed"]) + "."
        ),
        f"- **Completed trips picked up in the toll zone**, relative to trips within the outer boroughs, after seasonal "
        f"adjustment: {_ci_pct(prim)}; wild cluster bootstrap p = {_p(prim['wild_p'])}; "
        f"{prim['treated_zones']} toll-zone and {prim['control_zones']} control zones.",
        *_persistence_lines(res),
        f"- **Parallel trends (2023 vs 2024 placebo months):** wild bootstrap joint p = {_p(pt['wild_bootstrap_p'])}; "
        f"largest placebo month {np.expm1(pt['max_abs_pre']) * 100:.1f}%. Breakdown value M = {res['breakdown_m']:.2f} "
        "(post-period trend violation, as a multiple of the largest pre-period one, that would make the interval include 0).",
        f"- **Synthetic control:** mean post-period gap {sc['post_mean_gap_pct']:+.1f}%; placebo p = {sc['p_value']:.3f} "
        f"across {sc['donors']} donor zones (treated series: {sc.get('treated_series', 'toll-zone aggregate')}).",
        *(
            [
                f"  As registered, the treated series was the sum over toll-zone zones; its pre-period fit failed "
                f"(pre-fit RMSPE {res['synthetic_control_as_registered']['pre_rmspe']:.2f} log units), so the mean per "
                f"zone is used instead (ADR-0015 amendment 8, a correction made after seeing results)."
            ]
            if "synthetic_control_as_registered" in res
            else []
        ),
        f"- **Wait to pickup:** {_ci_pct(res['secondary']['wait_minutes_median'])}. "
        f"**Trip duration:** {_ci_pct(res['secondary']['duration_median'])}. "
        f"**Speed of trips inside each group:** {_ci_pct(res['secondary']['speed_within_group'])}.",
        "- Completed trips only: unserved requests are not in the data, so this is not a measure of demand.",
        "",
        "## 1. The policy",
        "",
        "| Fact | Detail |",
        "|---|---|",
        "| Start | 5 January 2025, 00:00 ([TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)) |",
        "| Zone | Manhattan local streets at or below 60th St; FDR Drive, West Side Highway / Route 9A and Hugh L. Carey connections excluded ([MTA](https://www.mta.info/fares-tolls/tolls/congestion-relief-zone/about)) |",
        "| Ride-hail charge | $1.50 per trip starting or ending in the zone (Uber, Lyft), any hour; $0.75 taxis ([MTA](https://www.mta.info/fares-tolls/tolls/congestion-relief-zone/taxi-fhv-tolls)) |",
        "| Car toll | $9 peak (weekdays 5-21 h, weekends 9-21 h), 75% less overnight |",
        "| Unchanged | NY State congestion surcharge since 2019: $2.75 per ride-hail trip touching Manhattan below 96th St ([TLC](https://www.nyc.gov/site/tlc/about/congestion-surcharge.page)) |",
        "| Anticipation | $15 plan due 30 Jun 2024, paused in June 2024; $9 plan announced 14 Nov 2024 ([NY1](https://ny1.com/nyc/all-boroughs/news/2024/11/14/congestion-pricing-to-resume-with-lower-tolls--hochul-announces)) |",
        "| Legal challenge | USDOT moved to rescind approval on 19 Feb 2025; the MTA sued and kept tolling; federal courts let the program continue ([NY1](https://ny1.com/nyc/all-boroughs/news/2025/02/19/trump-administration-pulls-approval-for-congestion-pricing)) |",
        "| Coincident shocks | Five-day return-to-office orders: Amazon from 2 Jan 2025, federal staff from 20 Jan 2025, JPMorgan from March 2025 ([NPR](https://www.npr.org/2025/01/02/nx-s1-5237654/amazons-return-to-office-policy-takes-effect-thursday)); Lyft credited the $1.50 back during January 2025 |",
        "",
        "## 2. Data and treatment geography",
        "",
        f"Completed Uber and Lyft trips from the TLC High Volume FHV records, 2023-01-01 to {end} "
        f"({res['sample']['zone_days']:,} zone-days in the main panel). "
        + (
            "The 2026 records were read only after the forecasting holdout had been scored. "
            if extension
            else "The 2026 records are the forecasting holdout and were not read. "
        )
        + "The toll zone is the MTA's list of 38 taxi zones "
        "([data.ny.gov yfdc-w5jh](https://data.ny.gov/d/yfdc-w5jh)).",
        "",
        f"**Does the geography match who was charged?** Share of {year} trips carrying the charge, by pickup and drop-off class "
        "(charged trips that neither start nor end in the zone passed through it):",
        "",
        "| Pickup class | Drop-off class | Trips | Charged share |",
        "|---|---|---|---|",
    ]
    for _, r in fee.sort_values(["pu_class", "do_class"]).iterrows():
        lines.append(
            f"| {r['pu_class']} | {r['do_class']} | {int(r['trips']):,} | {r['charged_share']:.1%} |"
        )
    lines += [
        "",
        "## 3. Methodology",
        "",
        "Units are pickup zones $z$ and days $t$. Treated units are the toll-zone pickup zones (all their trips are charged). "
        "Control units are outer-borough pickup zones, counting only trips that also end in the outer boroughs away from the "
        "airports, which are never charged unless they pass through the zone. $y_{zt}$ is the log of completed trips.",
        "",
        "**Difference in differences (primary).**",
        "",
        "$$y_{zt} = \\alpha_z + \\lambda_t + \\gamma_{g(z),\\,w(t)} + \\beta\\, D_z \\mathbb{1}[t \\ge \\text{5 Jan 2025}] + \\varepsilon_{zt}$$",
        "",
        "$\\alpha_z$ zone effects; $\\lambda_t$ date effects (weather, holidays, citywide prices); $\\gamma_{g,w}$ separate "
        "week-of-year seasonality for the treated and control groups, identified from two pre-policy seasons. "
        "$\\beta$ is the average change in log trips for treated zones relative to the counterfactual implied by "
        "the controls; $e^{\\beta}-1$ is reported. Fixed effects are absorbed by alternating projections.",
        "",
        "**Event study (year over year).** Seasonality enters as group $\\times$ month-of-year effects, and "
        "$D_z \\times \\text{month}$ indicators exist for "
        + ("2023, 2025 and 2026" if extension else "2023 and 2025 only")
        + ", so 2024 is the baseline year:",
        "",
        "$$y_{zt} = \\alpha_z + \\lambda_t + \\gamma_{g(z),\\,m(t)} + \\sum_{k \\notin 2024} \\delta_k\\, D_z \\mathbb{1}[t \\in k] + \\varepsilon_{zt}$$",
        "",
        "$\\delta_k$ for a month from 2025 on is the policy-period change relative to the same month of 2024; $\\delta_k$ for a 2023 "
        "month is a placebo, and $H_0: \\delta_{2023\\text{-}01} = \\dots = \\delta_{2023\\text{-}12} = 0$ is the parallel-trends "
        "test. A version with an indicator for every month was rejected before any real data were used: on synthetic data "
        "it absorbed the seasonality (ADR-0015, amendment 1).",
        "",
        "**Inference.** Errors are clustered by zone (CR1). Every headline p-value is a restricted wild cluster bootstrap "
        "(Rademacher weights, 9,999 draws, null imposed). The joint pre-trend test is also bootstrapped: on synthetic data "
        "with no pre-trend, the analytic cluster-robust F test rejected 45% of the time at the 5% level, the bootstrap 5% "
        "(ADR-0015, amendment 2). Two-way clustering by zone and date is reported as a check.",
        "",
        "**Sensitivity to pre-trends** (relative magnitudes, after Rambachan and Roth 2023): allowing the post-period "
        "violation of parallel trends to be up to $M$ times the largest placebo-month deviation, the breakdown value is "
        "$M^* = (|\\hat\\beta| - 1.96\\,\\widehat{se}) / \\max_k |\\hat\\delta_k^{2023}|$.",
        "",
        "**Synthetic control** (Abadie, Diamond and Hainmueller 2010). Weights $w \\ge 0$, $\\sum w_j = 1$ minimise "
        "$\\sum_{t \\in \\text{pre}} (Y_{1t} - \\sum_j w_j Y_{jt})^2$ over weekly log trips, fitted on 2023-01 to 2024-10. "
        "Inference: each control zone in turn is treated as if tolled; the p-value is the rank of the toll zone's "
        "post/pre RMSPE ratio among all units.",
        "",
        "**Interrupted time series.** Weekly toll-zone log trips on a trend, a level change and a slope change at "
        "5 January 2025, and three annual Fourier pairs, with Newey-West errors. It has no control group, so it is "
        "descriptive unless nothing else changed that week.",
        "",
        f"**Doubly robust DiD** (Sant'Anna and Zhao 2020). With $\\Delta Y_z$ the change in mean log trips ({year} vs 2024, "
        "same dates), propensity $p(X)$ and outcome model $m_0(X)$ fitted on controls,",
        "",
        "$$\\hat\\tau = \\frac{1}{n}\\sum_z \\Big[\\frac{D_z}{\\bar D} - \\frac{p(X_z)(1-D_z) / (1-p(X_z))}{\\overline{p(1-D)/(1-p)}}\\Big]\\,\\big(\\Delta Y_z - m_0(X_z)\\big).$$",
        "",
        "Covariates: 2023 log volume, 2023-24 growth, airport share and Manhattan-bound share of trips. Overlap is checked "
        "first; the estimate is shown as a result only if it holds.",
        "",
        "## 4. Results",
        "",
        "### Descriptive changes (no control group)",
        "",
        f"![Weekly trends]({rel['trends']})",
        "",
        f"Change in completed trips, 5 Jan - {study.end.day} {study.end:%b} {year} vs the same dates of 2024 (29 February excluded):",
        "",
        f"| Trip touches toll zone | Pickup class | 2024 | {year} | Change |",
        "|---|---|---|---|---|",
    ]
    for _, r in yoy.iterrows():
        lines.append(f"| {'yes' if r['touches_cbd'] else 'no'} | {r['pu_class']} | {int(r['2024']):,} | {int(r[str(year)]):,} | "
                     f"{r[f'change_{year}_vs_2024_pct']:+.1f}% |")  # fmt: skip
    tz = res["descriptive"]["toll_zone_share_pct"]
    lines += [
        "",
        "Share of all trips that start or end in the toll zone: "
        + ", ".join(f"{y}: {v:.1f}%" for y, v in sorted(tz.items()))
        + ".",
        "",
        f"![Borough shares]({rel['boroughs']})",
        "",
        "### Estimated effects",
        "",
        "| Method | Estimate | 95% interval | p | Notes |",
        "|---|---|---|---|---|",
        f"| DiD, primary | {_pct(prim['coef'])} | {_pct(prim['ci_low'])} to {_pct(prim['ci_high'])} | {_p(prim['wild_p'])} (wild) | zone-clustered |",
        f"| DiD, two-way clustered | {_pct(res['primary_two_way']['coef'])} | {_pct(res['primary_two_way']['ci_low'])} to "
        f"{_pct(res['primary_two_way']['ci_high'])} | {_p(res['primary_two_way']['p'])} | zone and date |",
        f"| Synthetic control | {sc['post_mean_gap_pct']:+.1f}% | n/a | {sc['p_value']:.3f} (placebo rank) | pre-fit RMSPE {sc['pre_rmspe']:.3f} |",
        f"| Interrupted time series (level) | {_pct(its['coef'])} | {_pct(its['ci_low'])} to {_pct(its['ci_high'])} | {_p(its['p'])} | toll zone only; descriptive |",
        f"| Doubly robust DiD | {dr['pct']:+.1f}% | {_pct(dr['ci_low'])} to {_pct(dr['ci_high'])} | n/a | "
        + (
            "overlap holds"
            if dr["supported"]
            else f"**not supported:** {dr['treated_share_ps_above_trim']:.0%} of toll-zone zones have propensity > 0.95"
        )
        + " |",
        "",
        f"![Event study]({rel['event']})",
        "",
        f"Parallel-trends test (twelve 2023 placebo months): wild bootstrap p = {_p(pt['wild_bootstrap_p'])}; "
        f"analytic F p = {_p(pt['analytic']['p_F'])} (known to over-reject here).",
        "",
        f"![Synthetic control]({rel['synth']})",
        "",
        "### Secondary outcomes (same DiD design)",
        "",
        "| Outcome | Estimate | 95% interval | Wild p |",
        "|---|---|---|---|",
    ]
    for name, label_ in (("wait_minutes_median", "Median wait, request to pickup"), ("duration_median", "Median trip duration"),
                         ("speed_within_group", "Speed, trips staying inside the group")):  # fmt: skip
        r = res["secondary"][name]
        lines.append(
            f"| {label_} | {_pct(r['coef'])} | {_pct(r['ci_low'])} to {_pct(r['ci_high'])} | {_p(r['wild_p'])} |"
        )
    mta = res["descriptive"][f"mta_speed_change_{year}_vs_2024_pct"]
    lines += [
        "",
        "Independent cross-check: MTA's published taxi and FHV speeds changed by "
        + ", ".join(f"{k} {v:+.1f}%" for k, v in mta.items())
        + f" ({year} vs the same months of 2024, {len(res['descriptive']['mta_speed_months_compared'])} months)."
        if mta
        else f"Independent cross-check: not available. The saved MTA speed file has no {year} months.",
        "",
        f"![MTA speeds]({rel['speeds']})",
        "",
        "## 5. Assumption tests, placebos and robustness",
        "",
        f"![Robustness]({rel['forest']})",
        "",
        "| Check | Estimate | 95% interval | Wild p | Zones (treated / control) |",
        "|---|---|---|---|---|",
    ]
    for k, r in res["checks"].items():
        name = CHECK_LABELS.get(k, k)
        if "error" in r:
            lines.append(f"| {name} | not estimable: {r['error']} | | | |")
        elif k == "levels":
            lines.append(f"| {name} | {r['coef']:+.1f} trips/zone-day ({r['pct_of_treated_pre_mean']:+.1f}% of the treated pre mean) | "
                         f"{r['ci_low']:+.1f} to {r['ci_high']:+.1f} | {_p(r.get('wild_p', float('nan')))} | {r['treated_zones']} / {r['control_zones']} |")  # fmt: skip
        else:
            wp = _p(r["wild_p"]) if "wild_p" in r else "n/a"
            lines.append(f"| {name} | {_pct(r['coef'])} | {_pct(r['ci_low'])} to {_pct(r['ci_high'])} | {wp} | "
                         f"{r['treated_zones']} / {r['control_zones']} |")  # fmt: skip
    lines += ["", "**Rule for causal language (pre-registered):**", ""]
    for c, ok in verdict["conditions"].items():
        lines.append(f"- {'met' if ok else '**not met**'}: `{c}`")
    lines += [""]
    if interp.exists():
        lines += [
            "## 6. Interpretation",
            "",
            "*Written after the results above were computed.*",
            "",
            interp.read_text("utf-8").strip(),
            "",
        ]
    lines += [
        "## 7. Limitations",
        "",
        "- **Completed trips only.** Requests that were never served are not recorded, so changes in demand and in "
        "unmet demand cannot be separated.",
        "- **The policy is a bundle.** The rider charge, the private-car toll and lighter traffic arrive together; "
        "their separate effects are not identified. The overnight check narrows this only slightly.",
        "- **Return-to-office orders coincide** with the start date and fall mostly on toll-zone offices. The weekend "
        "check reduces but cannot remove that confounding.",
        "- **Spillovers.** Control trips can pass through the zone (the geography table measures how often they were "
        "charged), and drivers move between areas, so wait times and speeds are equilibrium outcomes for the whole city.",
        "- **One treated region, one start date.** Inference relies on zone-level variation and placebo comparisons, "
        "not on repeated policy changes.",
        "- **Twenty-two post-policy months,** with November and December seen once after the charge, not twice."
        if extension
        else "- **Twelve post-policy months.** The extension to October 2026 is reported separately with this same plan "
        "(`phase3_2026/phase3_report.md`).",
        "",
        "## 8. Reproduce",
        "",
        "```",
        *(
            f"metropulse --profile extended policy --stage {s}{' --extension' if extension else ''}"
            for s in ("aggregate", "analyse", "report")
        ),
        "```",
    ]
    path = d / "phase3_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
