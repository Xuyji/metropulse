"""Phase 6 (ADR-0018): monitoring replay with thresholds set on 2024 variability.

The monitored model is the incumbent LightGBM refitted at each month start (Phase 4 point
files, 2024-03..2025-12). Thresholds come from the calibration weeks of 2024; 2025 shows how
the monitor behaves. Everything here is a historical replay of public data, not a live feed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from metropulse import data_quality as dq
from metropulse import drift, phase1, phase4
from metropulse import probabilistic as pr
from metropulse.config import Settings
from metropulse.features import wide
from metropulse.ingest import bronze_dir
from metropulse.ops import log, run_metadata, write_json
from metropulse.reliability import hour_period
from metropulse.research import load_frames

ALPHA = 1 / 26  # alert budget: one false alert per 26 weeks per family (ADR-0018)
MONTHLY_ALPHA = 1 - (1 - ALPHA) ** (365.25 / 12 / 7)
TARGET_ARL_DAYS = 182.0
CUSUM_K = 0.5
SLICE_Q = 0.10
ANOMALY_Q = 0.05
CAL_WEEKS = (date(2024, 3, 4), date(2024, 12, 23))  # first and last Monday
EVAL_WEEKS = (date(2025, 1, 6), date(2025, 12, 22))
CAL_DAYS = (date(2024, 3, 4), date(2024, 12, 29))
EVAL_DAYS = (date(2025, 1, 1), date(2025, 12, 31))
COVERAGE_START = date(2024, 5, 1)
VALIDITY_CAL_MONTHS = ("2023-01", "2024-12")
MONITORED = ["y_origin", "y_origin_lag1", "y_roll24", "y_roll168", "missing_share24",
             "y_same_hour_last_week", "y_same_hour_4wk_mean", "city_origin", "wait_p50_origin"]  # fmt: skip
SAMPLE = 50_000
SKEW_PER_MONTH = 2_000
FAMILIES = (
    "feature_drift",
    "feature_missingness",
    "prediction_drift",
    "concept_drift",
    "coverage",
    "completeness",
)
INJECTION_START = pd.Timestamp("2025-03-03")


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "phase6"
    d.mkdir(parents=True, exist_ok=True)
    return d


def work_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / "phase6"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mondays(first: date, last: date) -> list[pd.Timestamp]:
    return list(pd.date_range(first, last, freq="7D"))


def all_weeks() -> list[pd.Timestamp]:
    return mondays(*CAL_WEEKS) + mondays(*EVAL_WEEKS)


def phase_of(week: pd.Timestamp) -> str:
    return "calibration" if week.date() <= CAL_WEEKS[1] else "evaluation"


# ---------------------------------------------------------------- data


def replay_frame(settings: Settings) -> pd.DataFrame:
    """Phase 4 monthly-refit predictions with seasonal-naive forecasts and slice labels."""
    first = date(2024, 3, 1)
    frames = []
    for m in phase4.months(first, date(2025, 12, 1)):
        path = phase4.work_dir(settings) / f"point_{m:%Y-%m}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing: run `phase4 --stage predict`")
        frames.append(pd.read_parquet(path).drop(columns=["fit_seconds"], errors="ignore"))
    df = pd.concat(frames, ignore_index=True)
    panel, _ = load_frames(settings)
    y = wide(panel, "trips")
    snaive = y.shift(168).stack(future_stack=True)  # value 168 h before the target: always known
    key = pd.MultiIndex.from_arrays([df["target_time"], df["zone"]])
    df["snaive"] = snaive.reindex(key).to_numpy(float)
    df["hour_period"] = hour_period(df["target_time"].dt.hour).to_numpy()
    df["week"] = df["target_time"].dt.normalize() - pd.to_timedelta(
        df["target_time"].dt.dayofweek, "D"
    )
    return df


def feature_rows(settings: Settings) -> pd.DataFrame:
    """Horizon-1 rows of the Phase 1 feature frame (the features the model saw), 2023-2025."""
    path = phase1.work_dir(settings) / "dev_features.parquet"
    cols = ["origin", "zone", "target_time", "target_date", *MONITORED]
    t = pq.read_table(path, columns=cols, filters=[("horizon", "==", 1)])
    df: pd.DataFrame = t.to_pandas()
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df


# ---------------------------------------------------------------- families and thresholds


def family(values: pd.DataFrame, log_scale: bool, floor: float, alpha: float = ALPHA,
           cal: Callable[[pd.Series], pd.Series] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """values: columns window, component, value. Each component is standardised against its
    calibration windows (robust z, with `floor` as the smallest scale: the resolution of the
    component); the family statistic is the maximum z per window; the threshold is the GEV
    1 - alpha quantile of the calibration maxima."""
    is_cal = (
        cal
        if cal is not None
        else (lambda w: w.map(lambda x: phase_of(pd.Timestamp(x)) == "calibration"))
    )
    v = values.copy()
    v["z"] = np.nan
    for _comp, part in v.groupby("component"):
        c = part[is_cal(part["window"]).to_numpy()]
        v.loc[part.index, "z"] = drift.robust_z(
            part["value"].to_numpy(float), c["value"].to_numpy(float), log_scale, floor
        )
    top = v.dropna(subset=["z"]).sort_values("z").groupby("window").tail(1).set_index("window")
    fam = top[["z", "component"]].rename(columns={"z": "statistic", "component": "top_component"})
    cal_mask = is_cal(fam.index.to_series()).to_numpy()
    thr, capped = drift.family_threshold(fam.loc[cal_mask, "statistic"].to_numpy(float), alpha)
    fam["threshold"] = thr
    fam["alert"] = fam["statistic"] > thr
    fam["phase"] = np.where(cal_mask, "calibration", "evaluation")
    info = {"threshold": thr, "alpha": alpha, "calibration_windows": int(cal_mask.sum()),
            "calibration_windows_capped": capped,
            "calibration_alert_rate": float(fam.loc[cal_mask, "alert"].mean()),
            "evaluation_alert_rate": float(fam.loc[~cal_mask, "alert"].mean()) if (~cal_mask).any() else float("nan")}  # fmt: skip
    return fam.reset_index(), info


# ---------------------------------------------------------------- feature and prediction drift

Inject = Callable[[pd.DataFrame], pd.DataFrame]


def feature_drift_values(feats: pd.DataFrame, weeks: list[pd.Timestamp], seed: int,
                         inject: Inject | None = None) -> pd.DataFrame:  # fmt: skip
    """Every statistic for every monitored feature and week, against the training window of
    the model active that week (364 days before its month start), plus each feature's
    missing share. `inject` alters only the current week (validation experiments)."""
    refs: dict[pd.Timestamp, pd.DataFrame] = {}
    rows = []
    for w in weeks:
        m = w.replace(day=1)
        if m not in refs:
            r = feats[
                (feats["target_date"] >= m - pd.Timedelta(days=364)) & (feats["target_date"] < m)
            ]
            # seeded by month: injected and clean runs compare against the same reference rows
            refs[m] = r.sample(
                min(SAMPLE, len(r)), random_state=(seed + int(m.timestamp())) % (1 << 31)
            )
        cur = feats[(feats["target_time"] >= w) & (feats["target_time"] < w + pd.Timedelta(days=7))]
        if inject is not None and w >= INJECTION_START:
            cur = inject(cur)
        if len(cur) > SAMPLE:
            cur = cur.sample(SAMPLE, random_state=seed)
        for f in MONITORED:
            a, b = refs[m][f].to_numpy(float), cur[f].to_numpy(float)
            for name, fn in drift.STATISTICS.items():
                rows.append({"window": w, "stat": name, "component": f, "value": fn(a, b)})
            rows.append({"window": w, "stat": "missing", "component": f"{f}:missing",
                         "value": float(np.isnan(b).mean())})  # fmt: skip
    return pd.DataFrame(rows)


LOG_FLOOR = 1e-3  # log-scale divergences: a 0.1% relative change is the smallest scale


def drift_families(values: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, dict[str, Any]]]:
    """One feature-drift family per statistic (log of the statistic per feature). Missing
    shares are a separate data-quality family (`missingness_family`): they are near zero in
    most weeks and must not set the drift threshold."""
    out = {}
    for name in drift.STATISTICS:
        part = values[values["stat"] == name]
        out[name] = family(part[["window", "component", "value"]], log_scale=True, floor=LOG_FLOOR)
    return out


def missingness_family(values: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Missing share per monitored feature; resolution floor: one row in the weekly sample."""
    miss = values[values["stat"] == "missing"]
    return family(miss[["window", "component", "value"]], log_scale=False, floor=1 / SAMPLE)


def prediction_drift_values(rows: pd.DataFrame, weeks: list[pd.Timestamp], stat: str,
                            scale: float = 1.0) -> pd.DataFrame:  # fmt: skip
    """Per horizon: predictions of the week vs the previous four weeks of predictions.
    `scale` multiplies predictions from INJECTION_START (validation experiments)."""
    fn = drift.STATISTICS[stat]
    pred = rows["pred"].to_numpy(float) * np.where(
        rows["target_time"] >= INJECTION_START, scale, 1.0
    )
    out = []
    for h, part in rows.assign(p=pred).groupby("horizon"):
        by_week = {w: g["p"].to_numpy(float) for w, g in part.groupby("week")}
        for w in weeks:
            prev = [by_week.get(w - pd.Timedelta(days=7 * k)) for k in range(1, 5)]
            if any(p is None for p in prev) or w not in by_week:
                continue
            ref = np.concatenate([p for p in prev if p is not None])
            rng = np.random.default_rng(int(w.timestamp()))
            ref = rng.choice(ref, min(SAMPLE, len(ref)), replace=False)
            cur = by_week[w]
            cur = rng.choice(cur, min(SAMPLE, len(cur)), replace=False)
            out.append({"window": w, "component": f"h{h}", "value": fn(ref, cur)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- concept drift (labels)


def daily_concept(rows: pd.DataFrame, scale: float = 1.0) -> pd.DataFrame:
    """Daily log skill ratio log(MAE_model / MAE_seasonal-naive) and relative bias."""
    r = rows[rows["snaive"].notna() & rows["target"].notna()]
    pred = r["pred"].to_numpy(float) * np.where(r["target_time"] >= INJECTION_START, scale, 1.0)
    y = r["target"].to_numpy(float)
    d = pd.DataFrame({"day": r["target_time"].dt.normalize().to_numpy(), "e": np.abs(pred - y),
                      "en": np.abs(r["snaive"].to_numpy(float) - y), "b": pred - y, "y": y})  # fmt: skip
    g = d.groupby("day").sum()
    return pd.DataFrame({"log_skill": np.log(g["e"] / g["en"]), "bias": g["b"] / g["y"]})


def cusum_monitor(daily: pd.DataFrame, seed: int,
                  eval_days: tuple[date, date] = EVAL_DAYS) -> tuple[pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """Standardise each daily series on the calibration days, set h for the target in-control
    run length, record alarms, and test for a change point in each period."""
    cal = (daily.index >= pd.Timestamp(CAL_DAYS[0])) & (daily.index <= pd.Timestamp(CAL_DAYS[1]))
    ev = (daily.index >= pd.Timestamp(eval_days[0])) & (daily.index <= pd.Timestamp(eval_days[1]))
    out = pd.DataFrame(index=daily.index)
    info: dict[str, Any] = {}
    for col in ("log_skill", "bias"):
        c = daily.loc[cal, col]
        z = (daily[col] - c.mean()) / c.std()
        h, arl = drift.cusum_limit(z[cal].to_numpy(float), CUSUM_K, TARGET_ARL_DAYS, seed=seed)
        alarm = np.zeros(len(z), bool)
        path = np.full(len(z), np.nan)
        for mask in (cal, ev):  # each period restarts from zero
            idx = np.flatnonzero(mask)
            zz = z.to_numpy(float)[idx]
            for i in drift.cusum_alarms(zz, CUSUM_K, h):
                alarm[idx[i]] = True
            path[idx] = drift.cusum_path(zz, CUSUM_K, h)  # the statistic that alarms
        out[f"{col}_z"], out[f"{col}_cusum"] = z, path
        out[f"{col}_alarm"] = alarm
        info[col] = {"h": h, "estimated_arl_days": arl, "calibration_mean": float(c.mean()), "calibration_sd": float(c.std()),
                     "alarms_calibration": int(alarm[cal].sum()), "alarms_evaluation": int(alarm[ev].sum()),
                     "changepoint_p_calibration": drift.changepoint_pvalue(z[cal].to_numpy(float), seed=seed),
                     "changepoint_p_evaluation": drift.changepoint_pvalue(z[ev].to_numpy(float), seed=seed)}  # fmt: skip
    return out, info


def concept_weekly(daily_cusum: pd.DataFrame) -> pd.DataFrame:
    a = daily_cusum[["log_skill_alarm", "bias_alarm"]].any(axis=1)
    days = pd.DatetimeIndex(a.index)
    wk = a.groupby(days - pd.to_timedelta(days.dayofweek, unit="D")).any()
    return pd.DataFrame({"window": wk.index, "alert": wk.to_numpy()})


# ---------------------------------------------------------------- coverage, slices, anomalies


def coverage_weekly(settings: Settings, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """80% coverage of the adopted Phase 4 method (residual methods), weekly; the band is the
    calibration mean +/- z(1 - alpha/2) x the calibration-week standard deviation."""
    method = phase4.adopted_method(settings)
    used = method if method in phase4.RESIDUAL_METHODS else "static"
    calib = rows[rows["target_time"] < pd.Timestamp(COVERAGE_START)]
    test = rows[rows["target_time"] >= pd.Timestamp(COVERAGE_START)].reset_index(drop=True)
    q = phase4.holdout_intervals(settings, used, calib, test)
    lo, hi = q[:, list(pr.TAUS).index(0.1)], q[:, list(pr.TAUS).index(0.9)]
    y = test["target"].to_numpy(float)
    ok = ~np.isnan(y)
    cov = pd.Series(((y >= lo) & (y <= hi))[ok]).groupby(test.loc[ok, "week"].to_numpy()).mean()
    w = pd.DataFrame({"window": cov.index, "coverage": cov.to_numpy()})
    w = w[w["window"].isin(all_weeks())]
    w["phase"] = w["window"].map(phase_of)
    c = w.loc[w["phase"] == "calibration", "coverage"] - 0.8
    mean, sd = float(c.mean()), float(c.std())
    zcrit = float(stats.norm.ppf(1 - ALPHA / 2))
    w["statistic"] = np.abs(w["coverage"] - 0.8 - mean) / sd
    w["threshold"] = zcrit
    w["alert"] = w["statistic"] > zcrit
    band = (0.8 + mean - zcrit * sd, 0.8 + mean + zcrit * sd)
    return w, {"method_adopted": method, "method_monitored": used, "calibration_mean_gap": mean,
               "calibration_sd": sd, "band": band,
               "calibration_alert_rate": float(w.loc[w["phase"] == "calibration", "alert"].mean()),
               "evaluation_alert_rate": float(w.loc[w["phase"] == "evaluation", "alert"].mean())}  # fmt: skip


SLICES = {"borough_horizon": ["borough_name", "horizon"], "segment_horizon": ["segment", "horizon"],
          "hour_period": ["hour_period"], "near_holiday": ["near_holiday"]}  # fmt: skip


def slice_flags(
    rows: pd.DataFrame, family_alerts: pd.Series
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Weekly log skill per slice, one-sided p against the slice's calibration weeks, BH at
    SLICE_Q across slices per week; flagged slices in weeks without an aggregate alert are
    silent degradation."""
    r = rows[rows["snaive"].notna() & rows["target"].notna()].copy()
    r["e"], r["en"] = (r["pred"] - r["target"]).abs(), (r["snaive"] - r["target"]).abs()
    parts = []
    for kind, keys in SLICES.items():
        g = r.groupby(["week", *keys], observed=True)[["e", "en"]].sum().reset_index()
        g["slice"] = kind + ":" + g[keys].astype(str).agg("/".join, axis=1)
        parts.append(g[["week", "slice", "e", "en"]])
    s = pd.concat(parts, ignore_index=True)
    s = s[s["week"].isin(all_weeks()) & (s["en"] > 0)]
    s["log_skill"] = np.log(s["e"] / s["en"])
    s["phase"] = s["week"].map(phase_of)
    calib = (
        s[s["phase"] == "calibration"].groupby("slice")["log_skill"].agg(["mean", "std", "count"])
    )
    s = s.join(calib, on="slice")
    s = s[s["count"] >= 10]  # a slice needs a calibration history
    s["p"] = stats.norm.sf((s["log_skill"] - s["mean"]) / s["std"].clip(lower=1e-9))
    s["flag"] = False
    for _, idx in s.groupby("week").groups.items():
        s.loc[idx, "flag"] = pr.benjamini_hochberg(s.loc[idx, "p"].to_numpy(float), SLICE_Q)
    s["aggregate_alert"] = s["week"].map(family_alerts).fillna(False).astype(bool)
    s["silent"] = s["flag"] & ~s["aggregate_alert"]
    info = {"slices": int(s["slice"].nunique()), "q": SLICE_Q,
            "flag_rate_calibration": float(s.loc[s["phase"] == "calibration", "flag"].mean()),
            "flag_rate_evaluation": float(s.loc[s["phase"] == "evaluation", "flag"].mean()),
            "silent_weeks_evaluation": int(s.loc[(s["phase"] == "evaluation") & s["silent"], "week"].nunique())}  # fmt: skip
    return s, info


def anomalies_weekly(rows: pd.DataFrame) -> pd.DataFrame:
    """Zone-days flagged by conformal p-values with BH (Phase 4 detector), per week. Each
    month's p-values use only residuals observed before its earliest forecast."""
    out = []
    for m in phase4.months(COVERAGE_START, date(2025, 12, 1)):
        month = rows[
            (rows["target_time"] >= pd.Timestamp(m))
            & (rows["target_time"] < pd.Timestamp(phase4.add_months(m, 1)))
        ]
        hist = phase4.usable_history(rows[rows["target_time"] < pd.Timestamp(m)], m, 24)
        hist = hist[hist["target_time"] >= pd.Timestamp(phase4.add_months(m, -2))].dropna(
            subset=["target"]
        )
        month = month.dropna(subset=["target"])
        p = pr.conformal_pvalues(hist, month)
        flags = pr.zone_day_flags(month, p, ANOMALY_Q)
        out.append(flags)
    f = pd.concat(out, ignore_index=True)
    f["week"] = f["day"] - pd.to_timedelta(f["day"].dt.dayofweek, "D")
    return f.groupby("week").agg(zone_days=("flag", "size"), flagged=("flag", "sum")).reset_index()


# ---------------------------------------------------------------- data quality


def completeness_values(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for w in all_weeks():
        ref = panel[(panel["hour"] >= w - pd.Timedelta(days=364)) & (panel["hour"] < w)]
        expected = ref.loc[ref["status"] == "ok", "zone"].unique()
        c = dq.completeness(panel, w, expected)
        rows += [{"window": w, "component": "missing_zone_hours", "value": c["missing_zone_hours"]},
                 {"window": w, "component": "silent_zones", "value": c["silent_zones"]},
                 {"window": w, "component": "empty_hours", "value": c["empty_hours"]}]  # fmt: skip
    return pd.DataFrame(rows)


def validity_values(settings: Settings) -> pd.DataFrame:
    path = (
        settings.paths.reports_dir
        / "generated"
        / "actual"
        / settings.profile
        / "warehouse_run.json"
    )
    v = dq.validity_monthly(json.loads(path.read_text("utf-8")))
    v = v[v["month"] <= "2025-12"]
    return v.melt(id_vars="month", var_name="component", value_name="value").rename(
        columns={"month": "window"}
    )


def bronze_files(settings: Settings) -> dict[str, Path]:
    d = bronze_dir(settings)
    out = {}
    for p in sorted(d.glob(f"{settings.data.dataset}_tripdata_*.parquet")):
        month = p.stem.rsplit("_", 1)[-1]
        if month <= "2025-12":  # the 2026 holdout files are not opened (ADR-0013)
            out[month] = p
    return out


def skew_check(settings: Settings, panel: pd.DataFrame) -> pd.DataFrame:
    """Sample SKEW_PER_MONTH training rows a month (read one month at a time: the full frame
    has ~21 M rows) and recompute their features through the independent online path."""
    path = phase1.work_dir(settings) / "dev_features.parquet"
    cols = ["origin", "zone", "horizon", "target_time", *dq.SKEW_FEATURES]
    parts = []
    for m in phase4.months(date(2024, 3, 1), date(2025, 12, 1)):
        lo, hi = pd.Timestamp(m), pd.Timestamp(phase4.add_months(m, 1))
        g = pq.read_table(
            path, columns=cols, filters=[("target_time", ">=", lo), ("target_time", "<", hi)]
        ).to_pandas()
        parts.append(g.sample(min(SKEW_PER_MONTH, len(g)), random_state=settings.seed))
    sample = pd.concat(parts, ignore_index=True)
    return dq.skew_report(sample, dq.online_features(panel, sample))


# ---------------------------------------------------------------- validation experiments


INJECTIONS: dict[str, Inject] = {
    "unit_x1.1": lambda d: d.assign(**{f: d[f] * 1.1 for f in MONITORED if f.startswith("y_") or f == "city_origin"}),
    "unit_x1.25": lambda d: d.assign(**{f: d[f] * 1.25 for f in MONITORED if f.startswith("y_") or f == "city_origin"}),
    "unit_x1.5": lambda d: d.assign(**{f: d[f] * 1.5 for f in MONITORED if f.startswith("y_") or f == "city_origin"}),
    "missing_5pct": lambda d: d.assign(**{f: d[f].mask(np.random.default_rng(1).random(len(d)) < 0.05) for f in MONITORED}),
    "zone_outage_10pct": lambda d: d.assign(**{f: d[f].where(d["zone"] % 10 != 0, 0.0) for f in MONITORED if f.startswith("y_")}),
    "stale_wait": lambda d: d.assign(wait_p50_origin=float(d["wait_p50_origin"].dropna().iloc[0]) if d["wait_p50_origin"].notna().any() else np.nan),
}  # fmt: skip


def validation(
    feats: pd.DataFrame, rows: pd.DataFrame, base: dict[str, Any], seed: int
) -> pd.DataFrame:
    """Detection rate per method and injection, at each method's calibrated threshold, over
    the 2025 weeks from INJECTION_START; the rate without injection is the baseline."""
    weeks = all_weeks()
    later = [w for w in weeks if w >= INJECTION_START]
    out = []
    clean = base["feature_values"]
    for name, inj in INJECTIONS.items():
        injected = feature_drift_values(feats, later, seed, inj)
        vals = pd.concat([clean[~clean["window"].isin(later)], injected], ignore_index=True)
        for stat, (fam, _) in drift_families(vals).items():
            hit = fam[fam["window"].isin(later)]["alert"]
            base_rate = (
                base["feature_families"][stat][0].set_index("window").loc[later, "alert"].mean()
            )
            out.append({"injection": name, "method": stat, "detection_rate": float(hit.mean()),
                        "baseline_alert_rate": float(base_rate), "weeks": len(later)})  # fmt: skip
        mfam, _ = missingness_family(vals)
        out.append({"injection": name, "method": "missingness",
                    "detection_rate": float(mfam[mfam["window"].isin(later)]["alert"].mean()),
                    "baseline_alert_rate": float(base["missing_family"].set_index("window").loc[later, "alert"].mean()),
                    "weeks": len(later)})  # fmt: skip
    # model regression: predictions x 1.15 from INJECTION_START. The prediction reference is the
    # previous four weeks, so it absorbs a lasting shift: score the first alert, not a rate.
    for stat in drift.STATISTICS:
        fam, _ = family(
            prediction_drift_values(rows, weeks, stat, 1.15), log_scale=True, floor=LOG_FLOOR
        )
        hits = fam[fam["window"].isin(later) & fam["alert"]]["window"]
        delay = float((hits.min() - INJECTION_START).days) if len(hits) else float("nan")
        out.append({"injection": "regression_x1.15", "method": f"prediction_{stat}",
                    "detection_delay_days": delay, "detected_within_28_days": bool(delay <= 27),
                    "weeks": len(later)})  # fmt: skip
    daily, _ = cusum_monitor(daily_concept(rows, 1.15), seed)
    after = daily[daily.index >= INJECTION_START]
    for col in ("log_skill", "bias"):
        first = after.index[after[f"{col}_alarm"].to_numpy()]
        delay = float((first[0] - INJECTION_START).days) if len(first) else float("nan")
        out.append({"injection": "regression_x1.15", "method": f"cusum_{col}", "detection_delay_days": delay,
                    "detected_within_28_days": bool(delay <= 27), "weeks": len(later)})  # fmt: skip
    return pd.DataFrame(out)


def primary_statistic(valid: pd.DataFrame) -> str:
    """ADR-0018: highest mean detection rate over the feature injections; ties within 0.05
    go to PSI."""
    feat = valid[valid["method"].isin(drift.STATISTICS)]
    mean = feat.groupby("method")["detection_rate"].mean()
    best = str(mean.idxmax())
    return "psi" if mean["psi"] >= mean[best] - 0.05 else best


# ---------------------------------------------------------------- the stage


def run_monitor(settings: Settings) -> dict[str, Any]:
    run_info = run_metadata(settings)
    out = out_dir(settings)
    rows = replay_frame(settings)
    feats = feature_rows(settings)
    panel, _ = load_frames(settings)
    panel = panel[panel["hour"] < pd.Timestamp("2026-01-01")]  # holdout never loaded
    weeks = all_weeks()

    fv = feature_drift_values(feats, weeks, settings.seed)
    fams = drift_families(fv)
    miss, miss_info = missingness_family(fv)
    pfams = {
        s: family(prediction_drift_values(rows, weeks, s), log_scale=True, floor=LOG_FLOOR)
        for s in drift.STATISTICS
    }
    log("phase6.drift", weeks=len(weeks))
    daily, cusum_info = cusum_monitor(daily_concept(rows), settings.seed)
    cov, cov_info = coverage_weekly(settings, rows)
    comp, comp_info = family(completeness_values(panel), log_scale=False, floor=1.0)  # counts
    vv = validity_values(settings)
    lo, hi = VALIDITY_CAL_MONTHS
    # log rates with a one-per-million offset; floor 0.1 on the log scale (a 10% change) only
    # matters for a rate that never varied in 2023-2024
    vv = vv.assign(value=np.log(vv["value"] + 1e-6))
    val, val_info = family(vv, log_scale=False, floor=0.1, alpha=MONTHLY_ALPHA,
                           cal=lambda w: (w >= lo) & (w <= hi))  # fmt: skip
    valid = validation(feats, rows, {"feature_values": fv, "feature_families": fams, "missing_family": miss,
                                     "prediction_families": pfams}, settings.seed)  # fmt: skip
    primary = primary_statistic(valid)

    timeline = []
    for name, fam in (("feature_drift", fams[primary][0]), ("prediction_drift", pfams[primary][0]),
                      ("feature_missingness", miss), ("coverage", cov), ("completeness", comp)):  # fmt: skip
        timeline.append(
            fam.assign(family=name)[["family", "window", "statistic", "threshold", "alert"]]
        )
    timeline.append(
        concept_weekly(daily).assign(family="concept_drift", statistic=np.nan, threshold=np.nan)
    )
    tl = pd.concat(timeline, ignore_index=True)
    tl = tl[tl["window"].isin(weeks)]
    tl["phase"] = tl["window"].map(phase_of)
    agg = tl.groupby("window")["alert"].any()
    slices, slice_info = slice_flags(rows, agg)
    anomalies = anomalies_weekly(rows)
    schema = dq.schema_report(bronze_files(settings))
    skew = skew_check(settings, panel)

    tl.to_csv(out / "alert_timeline.csv", index=False)
    fv.to_csv(out / "feature_drift_values.csv", index=False)
    pd.concat([f.assign(method=s) for s, (f, _) in fams.items()]).to_csv(
        out / "feature_drift_families.csv", index=False
    )
    pd.concat([f.assign(method=s) for s, (f, _) in pfams.items()]).to_csv(
        out / "prediction_drift_families.csv", index=False
    )
    daily.reset_index(names="day").to_csv(out / "concept_daily.csv", index=False)
    cov.to_csv(out / "coverage_weekly.csv", index=False)
    comp.to_csv(out / "completeness_weekly.csv", index=False)
    miss.to_csv(out / "missingness_weekly.csv", index=False)
    val.to_csv(out / "validity_monthly.csv", index=False)
    slices.to_csv(out / "slice_flags.csv", index=False)
    anomalies.to_csv(out / "anomalies_weekly.csv", index=False)
    schema.to_csv(out / "schema.csv", index=False)
    skew.to_csv(out / "skew.csv", index=False)
    valid.to_csv(out / "method_comparison.csv", index=False)
    rates = tl.groupby(["family", "phase"])["alert"].mean().unstack()
    summary = {
        "provenance": "evaluation", "replay": "historical replay of public data, not a live feed",
        "alpha_per_family_week": ALPHA, "primary_drift_statistic": primary,
        "feature_drift": {s: i for s, (_, i) in fams.items()},
        "prediction_drift": {s: i for s, (_, i) in pfams.items()},
        "feature_missingness": miss_info,
        "concept_drift": cusum_info, "coverage": cov_info, "completeness": comp_info,
        "validity": val_info, "slices": slice_info,
        "alert_rates": {f: {k: float(v) for k, v in r.items()} for f, r in rates.iterrows()},
        "schema_gate_pass": bool(schema["gate_pass"].all()),
        "skew_mismatches": int(skew["mismatches"].sum()), "run": run_info,
    }  # fmt: skip
    write_json(out / "phase6_monitor.json", summary)
    log("phase6.monitored", primary=primary)
    return summary
