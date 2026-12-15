"""Phase 3 analysis (ADR-0015): every pre-registered estimate, assumption test, placebo and
robustness check, run from the daily aggregates in policy.py. Results go to
reports/generated/actual/<profile>/phase3/ as CSV and one JSON summary; nothing is hand-entered.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse import causal
from metropulse.config import Settings
from metropulse.ops import log, run_metadata, write_json
from metropulse.policy import AIRPORTS, ANNOUNCED, MAIN, OUTER, POLICY_START, Study, policy_dir

MIN_DAILY = 20  # ADR-0015 amendment 4: a unit must average >= 20 trips/day before the announcement
HEADLINE_REPS, CHECK_REPS = 9999, 999
DOWNTOWN_BROOKLYN = (33, 65, 66, 97)
RIVER_ADJACENT = (7, 33, 34, 65, 66, 80, 97, 112, 145, 146, 179, 193, 223, 226, 255, 256, 260)


def out_dir(settings: Settings, study: Study = MAIN) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / study.folder
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- panels


def zone_panel(units: pd.DataFrame, treated_kind: str, control_kind: str = "control",
               value: str = "trips", min_daily: float = MIN_DAILY) -> pd.DataFrame:  # fmt: skip
    """Zone-day panel of one treated kind against the control kind, eligible zones only."""
    u = units[units["kind"].isin([treated_kind, control_kind])].copy()
    u["date"] = pd.to_datetime(u["date"])
    pre = u["date"] < ANNOUNCED
    pre_mean = (
        u[pre].groupby("pu")[value].sum() / u.loc[pre, "date"].nunique()
    )  # on the analysed column
    keep = pre_mean[pre_mean >= min_daily].index
    u = u[u["pu"].isin(keep)].copy()
    u["zone"] = u["pu"]
    u["treated"] = (u["kind"] == treated_kind).astype(float)
    u["post"] = (u["date"] >= POLICY_START).astype(float)
    u["treat_post"] = u["treated"] * u["post"]
    u["group"] = u["treated"].astype(int)
    u["woy"] = u["date"].dt.isocalendar().week.astype(int)
    u["group_woy"] = u["group"].astype(str) + "_" + u["woy"].astype(str)
    u["pre_mean"] = u["zone"].map(pre_mean)
    u = u[u[value] > 0].copy()  # log outcome: zero days are dropped and counted in the summary
    u["y"] = np.log(u[value].astype(float))
    return u.reset_index(drop=True)


def did(panel: pd.DataFrame, reps: int, seed: int, fe: tuple[str, ...] = ("zone", "date", "group_woy"),
        cluster: tuple[str, ...] = ("zone",), y: str = "y", weights: str | None = None) -> dict[str, Any]:  # fmt: skip
    fit, yy, xx, absorb = causal.twfe(panel, y, ["treat_post"], list(fe), list(cluster), weights)
    row = fit.table().loc["treat_post"]
    out: dict[str, Any] = {k: float(row[k]) for k in ("coef", "se", "ci_low", "ci_high", "p")}
    out |= {"pct": float(np.expm1(row["coef"]) * 100) if y == "y" else float("nan"),
            "treated_zones": int(panel.loc[panel["treated"] == 1, "zone"].nunique()),
            "control_zones": int(panel.loc[panel["treated"] == 0, "zone"].nunique()),
            "obs": len(panel), "clusters": list(cluster)}  # fmt: skip
    if reps and weights is None:
        out["wild_p"] = causal.wild_cluster_p(
            yy, xx, 0, panel[cluster[0]].to_numpy(), reps, seed, absorb
        )
    return out


def weekly(panel: pd.DataFrame) -> pd.DataFrame:
    w = panel.copy()
    w["week"] = w["date"].dt.to_period("W-SAT").dt.start_time
    g = w.groupby(["zone", "week"]).agg(trips=("trips", "sum"), treated=("treated", "first"),
                                         days=("date", "nunique")).reset_index()  # fmt: skip
    g = g[g["days"] == 7].copy()
    g["date"] = g["week"]
    g["post"] = (g["week"] >= POLICY_START).astype(float)
    g["treat_post"] = g["treated"] * g["post"]
    g["group_woy"] = (
        g["treated"].astype(int).astype(str) + "_" + g["week"].dt.isocalendar().week.astype(str)
    )
    g["y"] = np.log(g["trips"].astype(float))
    return g


# ---------------------------------------------------------------- the analysis


def run(settings: Settings, zones: pd.DataFrame, study: Study = MAIN) -> dict[str, Any]:
    run_info = run_metadata(settings)
    seed = settings.seed
    src = policy_dir(settings, study)
    units = pd.read_parquet(src / "units.parquet")
    flows = pd.read_parquet(src / "flows.parquet")
    out = out_dir(settings, study)
    res: dict[str, Any] = {
        "run": run_info,
        "period": ["2023-01-01", str(study.end.date())],
        "policy_start": str(POLICY_START.date()),
    }

    base = zone_panel(units, "treated")
    res["sample"] = {"treated_zones": int(base.loc[base["treated"] == 1, "zone"].nunique()),
                     "control_zones": int(base.loc[base["treated"] == 0, "zone"].nunique()),
                     "zone_days": len(base), "min_daily_pre": MIN_DAILY}  # fmt: skip

    # 1. primary DiD and its clustering variants
    res["primary"] = did(base, HEADLINE_REPS, seed)
    res["primary_two_way"] = did(base, 0, seed, cluster=("zone", "date"))
    log(
        "policy.primary",
        **{k: v for k, v in res["primary"].items() if k in ("coef", "se", "wild_p")},
    )

    # 2. event study, parallel trends, breakdown
    fit, names, yy, xx, ev_absorb = causal.event_study(
        base,
        "y",
        "treated",
        "date",
        "group",
        [2023, *range(2025, study.year + 1)],
        ["zone", "date"],
        ["zone"],
    )
    ev = fit.table()
    ev.to_csv(out / "event_study.csv")
    pre_idx = [i for i, n in enumerate(names) if n.startswith("m_2023")]
    pre_names = [names[i] for i in pre_idx]
    res["parallel_trends"] = {
        "wild_bootstrap_p": causal.wild_cluster_wald_p(yy, xx, pre_idx, base["zone"].to_numpy(), HEADLINE_REPS, seed, ev_absorb),
        "analytic": causal.wald(fit, pre_names),
        "max_abs_pre": float(ev.loc[pre_names, "coef"].abs().max()),
    }  # fmt: skip
    res["breakdown_m"] = causal.breakdown_m(
        res["primary"]["coef"], res["primary"]["se"], ev.loc[pre_names, "coef"].to_numpy()
    )

    if study.year > 2025:
        res["persistence"] = persistence(fit, study)

    # 3. synthetic control (weekly, toll-zone aggregate vs control zones)
    wk = weekly(base)
    n_treated = wk.loc[wk["treated"] == 1, "zone"].nunique()
    per_week = wk[wk["treated"] == 1].groupby("week")["trips"].agg(["sum", "count"])
    complete = (
        per_week["count"] == n_treated
    )  # a week missing a toll-zone zone would dip artificially
    tr = per_week.loc[complete, "sum"]
    donors = wk[wk["treated"] == 0].pivot(index="week", columns="zone", values="trips")

    def synth_on(treated_series: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
        panel = (
            pd.concat([treated_series.rename("toll_zone"), donors], axis=1)
            .dropna(axis=1)
            .astype(float)
        )
        panel = panel.apply(np.log)
        panel.columns = panel.columns.astype(str)
        idx = panel.index
        pre, post = idx < pd.Timestamp("2024-11-01"), idx >= POLICY_START
        return panel, causal.synth_control(panel, "toll_zone", np.asarray(pre), np.asarray(post))

    def summary(sc: dict[str, Any], panel: pd.DataFrame) -> dict[str, Any]:
        return {k: sc[k] for k in ("rmspe_ratio", "p_value", "pre_rmspe", "post_mean_gap")} | {
            "weeks_dropped_incomplete": int((~complete).sum()), "donors": int(panel.shape[1] - 1),
            "post_mean_gap_pct": float(np.expm1(sc["post_mean_gap"]) * 100)}  # fmt: skip

    # As registered, the treated series was the SUM over toll-zone zones; no weighted average of
    # single donor zones reaches that level, so the fit failed (constant ~log(38) gap). The
    # analysed series is the MEAN per toll-zone zone (ADR-0015 amendment 8, after results).
    reg_panel, reg = synth_on(tr)
    sc_panel, sc = synth_on(tr / n_treated)
    pd.DataFrame({"actual": sc_panel["toll_zone"], "gap": sc["gap"]}).to_csv(
        out / "synth_paths.csv"
    )
    pd.Series(sc["placebo_ratios"], name="rmspe_ratio").to_csv(out / "synth_placebo_ratios.csv")
    grp = wk.groupby(["week", "treated"])["trips"].sum().unstack()
    grp.columns = ["control", "toll_zone"]
    grp.to_csv(out / "weekly_groups.csv")
    sc["weights"][sc["weights"] > 1e-3].sort_values(ascending=False).rename("weight").to_csv(
        out / "synth_weights.csv"
    )
    res["synthetic_control"] = summary(sc, sc_panel) | {
        "treated_series": "mean weekly trips per toll-zone zone (ADR-0015 amendment 8)"
    }
    res["synthetic_control_as_registered"] = summary(reg, reg_panel) | {
        "treated_series": "sum over toll-zone zones (as registered)",
        "note": "outside the donors' convex hull: the pre-period fit failed, so this estimate is not interpretable"}  # fmt: skip

    # 4. interrupted time series (toll zone only: descriptive unless no coincident shock)
    its = causal.its(np.log(tr[tr.index <= study.end]), POLICY_START)
    its.to_csv(out / "its.csv")
    res["its"] = {
        k: float(v)
        for k, v in its.loc["level_change"].to_dict().items()
        if k in ("coef", "se", "ci_low", "ci_high", "p")
    }

    # 5. doubly robust DiD (zone level), with the overlap check first
    res["dr_did"] = _dr(base, flows, seed, study)

    # 6. assumption checks, placebos, robustness
    checks: dict[str, Callable[[], dict[str, Any]]] = {
        "anticipation_window_dropped": lambda: did(base[~base["date"].between(ANNOUNCED, POLICY_START - pd.Timedelta(days=1))], CHECK_REPS, seed),
        "placebo_date_2024_01_07": lambda: _placebo_date(base, seed),
        "placebo_geography_downtown_brooklyn": lambda: _placebo_geo(units, seed),
        "spillover_manhattan_north": lambda: did(zone_panel(units, "spill_mn"), CHECK_REPS, seed),
        "spillover_airports": lambda: did(zone_panel(units, "spill_air"), CHECK_REPS, seed),
        "controls_without_river_adjacent": lambda: did(base[~((base["treated"] == 0) & base["zone"].isin(RIVER_ADJACENT))], CHECK_REPS, seed),
        "weekends_only": lambda: did(base[base["date"].dt.dayofweek >= 5], CHECK_REPS, seed),
        "weekdays_only": lambda: did(base[base["date"].dt.dayofweek < 5], CHECK_REPS, seed),
        "overnight_0_5h": lambda: did(zone_panel(units, "treated", value="trips_overnight", min_daily=5), CHECK_REPS, seed),
        "levels": lambda: _levels(base, seed),
        "january_dropped": lambda: did(base[base["date"].dt.month != 1], CHECK_REPS, seed),
        "weekly_aggregation": lambda: did(weekly(base), CHECK_REPS, seed, fe=("zone", "date", "group_woy")),
        "volume_weighted": lambda: did(base, 0, seed, weights="pre_mean"),
    }  # fmt: skip
    for b in OUTER:
        drop = set(zones.loc[zones["Borough"] == b, "LocationID"])
        checks[f"controls_without_{b.lower().replace(' ', '_')}"] = _without(base, drop, seed)
    res["checks"] = {}
    for name, fn in checks.items():
        try:
            res["checks"][name] = fn()
        except ValueError as e:  # e.g. too few zones for a slice: recorded, not hidden
            res["checks"][name] = {"error": str(e)}
        log("policy.check", name=name)

    # 7. secondary outcomes (headline: wild bootstrap with the full draw count)
    res["secondary"] = {}
    for name, col in (("wait_minutes_median", "wait_p50"), ("duration_median", "dur_p50_s")):
        p = base[base[col] > 0].copy()
        p["y_sec"] = np.log(p[col].astype(float))
        r = did(p, HEADLINE_REPS, seed, y="y_sec")
        r["pct"] = float(np.expm1(r["coef"]) * 100)
        res["secondary"][name] = r
    sp = base[base["within_hours"] > 1].copy()  # at least one hour of within-group driving that day
    sp["y_sec"] = np.log(sp["within_miles"] / sp["within_hours"])
    r = did(sp, HEADLINE_REPS, seed, y="y_sec")
    r["pct"] = float(np.expm1(r["coef"]) * 100)
    res["secondary"]["speed_within_group"] = r

    # 8. descriptive tables (labelled as such in the report)
    res["descriptive"] = _descriptives(settings, flows, zones, out, study)
    res["language"] = language_verdict(res)
    write_json(out / "phase3_results.json", res)
    log("policy.analyse", verdict=res["language"]["label"])
    return res


def persistence(fit: causal.Fit, study: Study) -> dict[str, Any]:
    """Amendment 13: did the gap to 2024 change after the first policy year? Mean event-study
    coefficient of the last year minus that of 2025, over the calendar months both have."""
    months = range(1, study.end.month + 1)

    def mean_over(*years: int) -> pd.Series:
        w = pd.Series(0.0, index=fit.coef.index)
        for sign, y in zip((1, -1), years, strict=False):
            w[[f"m_{y}-{m:02d}" for m in months]] = sign / len(months)
        return w

    def estimate(w: pd.Series) -> dict[str, float]:
        v = w.to_numpy(float)
        c = float(v @ fit.coef.to_numpy(float))
        se = float(np.sqrt(v @ fit.vcov.to_numpy(float) @ v))
        return {"coef": c, "se": se, "ci_low": c - causal.Z95 * se, "ci_high": c + causal.Z95 * se}

    return {"months": [1, study.end.month],
            **{str(y): estimate(mean_over(y)) for y in (2023, 2025, study.year)},
            "change": estimate(mean_over(study.year, 2025))}  # fmt: skip


def _without(base: pd.DataFrame, drop: set[int], seed: int) -> Callable[[], dict[str, Any]]:
    return lambda: did(base[~((base["treated"] == 0) & base["zone"].isin(drop))], CHECK_REPS, seed)


def _placebo_date(base: pd.DataFrame, seed: int) -> dict[str, Any]:
    p = base[base["date"] < ANNOUNCED].copy()  # amendment 5: ends before the toll was announced
    p["post"] = (p["date"] >= pd.Timestamp("2024-01-07")).astype(float)
    p["treat_post"] = p["treated"] * p["post"]
    return did(p, CHECK_REPS, seed)


def _placebo_geo(units: pd.DataFrame, seed: int) -> dict[str, Any]:
    u = units[units["kind"] == "control"].copy()
    u.loc[u["pu"].isin(DOWNTOWN_BROOKLYN), "kind"] = "placebo"
    return did(zone_panel(u, "placebo"), CHECK_REPS, seed)


def _levels(base: pd.DataFrame, seed: int) -> dict[str, Any]:
    p = base.copy()
    p["y_lvl"] = p["trips"].astype(float)
    r = did(p, CHECK_REPS, seed, y="y_lvl")
    pre_treated = float(p.loc[(p["treated"] == 1) & (p["post"] == 0), "trips"].mean())
    r["pct_of_treated_pre_mean"] = r["coef"] / pre_treated * 100
    return r


def _dr(base: pd.DataFrame, flows: pd.DataFrame, seed: int, study: Study) -> dict[str, Any]:
    b = base.copy()
    window = _same_dates(b["date"], study)
    y24 = b[window & (b["date"].dt.year == 2024)].groupby("zone")["y"].mean()
    y_last = b[window & (b["date"].dt.year == study.year)].groupby("zone")["y"].mean()
    y23 = b[window & (b["date"].dt.year == 2023)].groupby("zone")["y"].mean()
    f = (
        flows[pd.to_datetime(flows["date"]).dt.year == 2023]
        .groupby(["pu", "do_class"])["trips"]
        .sum()
        .unstack(fill_value=0)
    )
    share = f.div(f.sum(axis=1), axis=0)
    z = pd.DataFrame({"dy": y_last - y24, "lvl": y23, "growth": y24 - y23,
                      "air": share.get("airport", 0), "to_mn": share.get("cbd", 0) + share.get("manhattan_north", 0)}).dropna()  # fmt: skip
    d = b.groupby("zone")["treated"].first().reindex(z.index).to_numpy()
    x = z[["lvl", "growth", "air", "to_mn"]].to_numpy()
    r = causal.dr_did(z["dy"].to_numpy(), d, x, reps=999, seed=seed)
    r["pct"] = float(np.expm1(r["att"]) * 100)
    r["zones"] = len(z)
    return r


def _same_dates(date: pd.Series, study: Study) -> pd.Series:
    """5 January to the study's last calendar month, in every year."""
    keep: pd.Series = date.dt.dayofyear.ge(5) & date.dt.month.le(study.end.month)
    return keep


def _descriptives(
    settings: Settings, flows: pd.DataFrame, zones: pd.DataFrame, out: Path, study: Study
) -> dict[str, Any]:
    """Before/after tables. Descriptive only: no control group, no adjustment."""
    cbd = set(
        json.loads((policy_dir(settings, study) / "aggregate.json").read_text("utf-8"))["cbd_zones"]
    )
    f = flows.copy()
    f["date"] = pd.to_datetime(f["date"])
    f["month"] = f["date"].dt.to_period("M").astype(str)
    boro = zones.set_index("LocationID")["Borough"]
    f["pu_borough"] = f["pu"].map(boro).fillna("Unknown")
    f["pu_class"] = np.select([f["pu"].isin(cbd), f["pu"].isin(AIRPORTS), f["pu_borough"] == "Manhattan",
                               f["pu_borough"].isin(OUTER)], ["cbd", "airport", "manhattan_north", "outer"], "other")  # fmt: skip
    f.groupby(["month", "pu_borough"])["trips"].sum().unstack().to_csv(
        out / "monthly_pickups_by_borough.csv"
    )
    f.groupby(["month", "do_class"])["trips"].sum().unstack().to_csv(
        out / "monthly_trips_by_destination_class.csv"
    )
    # Geography check: which origin-destination classes actually carried the charge
    # in the study's last year.
    last = f[(f["date"] >= POLICY_START) & (f["date"].dt.year == study.year)]
    fee = last.groupby(["pu_class", "do_class"])[["trips", "fee_trips"]].sum()
    fee["charged_share"] = fee["fee_trips"] / fee["trips"]
    fee.to_csv(out / f"charge_by_od_class_{study.year}.csv")
    # Year-over-year change by flow class, same calendar window.
    f["touches_cbd"] = f["pu"].isin(cbd) | (f["do_class"] == "cbd")
    leap_day = (f["date"].dt.month == 2) & (f["date"].dt.day == 29)  # 2024 only
    w = f[_same_dates(f["date"], study) & ~leap_day]
    yoy = w.groupby([w["date"].dt.year, "touches_cbd", "pu_class"])["trips"].sum().unstack(0)
    yoy[f"change_{study.year}_vs_2024_pct"] = (yoy[study.year] / yoy[2024] - 1) * 100
    yoy.to_csv(out / "yoy_by_flow_class.csv")
    share = w.groupby([w["date"].dt.year, "touches_cbd"])["trips"].sum().unstack()
    share = (share[True] / share.sum(axis=1) * 100).rename("share_of_trips_touching_toll_zone_pct")
    share.to_csv(out / "toll_zone_share_by_year.csv")
    # Independent cross-check: MTA's own monthly speeds for taxis and for-hire vehicles.
    speeds = pd.DataFrame(
        json.loads(
            (
                settings.paths.data_dir
                / "bronze"
                / "external"
                / "raw"
                / "policy"
                / "cbd_speeds.json"
            ).read_text("utf-8")
        )
    )
    speeds["month"] = pd.to_datetime(speeds["month"])
    speeds["speed"] = speeds["zonal_speed"].astype(float)
    sp = speeds.pivot(index="month", columns="zone", values="speed")
    sp.to_csv(out / "mta_monthly_speeds.csv")
    years = pd.DatetimeIndex(sp.index).year
    both = sp[years == study.year].copy()
    prior = sp[years == 2024].copy()
    prior.index = prior.index + pd.DateOffset(years=study.year - 2024)
    common = both.index.intersection(prior.index)
    mta = ((both.loc[common] / prior.loc[common] - 1) * 100).mean().to_dict()
    return {"toll_zone_share_pct": {int(k): float(v) for k, v in share.items()},
            f"mta_speed_change_{study.year}_vs_2024_pct": {str(k): float(v) for k, v in mta.items() if len(common)},
            "mta_speed_months_compared": [str(m.date()) for m in common]}  # fmt: skip


def language_verdict(res: dict[str, Any]) -> dict[str, Any]:
    """ADR-0015's rule, applied mechanically to the computed results."""
    c = res["checks"]
    prim = res["primary"]
    cond = {
        "parallel_trends_not_rejected": res["parallel_trends"]["wild_bootstrap_p"] >= 0.05,
        "anticipation_clean": c["anticipation_window_dropped"].get("ci_low", np.inf) <= prim["coef"] <= c["anticipation_window_dropped"].get("ci_high", -np.inf),
        "placebo_date_clean": c["placebo_date_2024_01_07"].get("wild_p", 0) >= 0.05,
        "placebo_geography_clean": c["placebo_geography_downtown_brooklyn"].get("wild_p", 0) >= 0.05,
        "weekend_sign_agrees": np.sign(c["weekends_only"].get("coef", 0)) == np.sign(prim["coef"]),
    }  # fmt: skip
    ok = all(cond.values())
    return {"conditions": {k: bool(v) for k, v in cond.items()},
            "label": "causal estimate" if ok else "difference-in-differences association",
            "failed": [k for k, v in cond.items() if not v]}  # fmt: skip
