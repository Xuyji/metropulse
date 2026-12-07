"""End-to-end probabilistic forecasting + reliability run on the gold layer of one profile.

Demand: hourly completed trips per zone, horizons from config, quantiles (lower, median, upper).
Wait time: trip-level request-to-pickup seconds, predicted 1 hour ahead of the request hour.
Everything is trained on `train`, calibrated on `calib`, and evaluated once on `test`.
Outputs go to reports/generated/actual/<profile>/reliability/.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from metropulse.config import Settings
from metropulse.contracts import check
from metropulse.features import (
    CATEGORICAL,
    FEATURES,
    WAIT_CATEGORICAL,
    WAIT_FEATURES,
    assign_split,
    build_features,
    build_wait_features,
    volume_segment,
)
from metropulse.intervals import (
    Array,
    apply_offsets,
    cqr_offsets,
    crossing_mask,
    evaluate,
    fix_crossing,
    pinball,
    validate,
)
from metropulse.models import fit_quantiles, predict
from metropulse.monitoring import (
    alerts,
    alerts_frame,
    drift_by_window,
    residual_anomalies,
    retrain_triggers,
)
from metropulse.ops import log, run_metadata, write_json
from metropulse.report import write_observability_report
from metropulse.sources import month_range

DRIFT_FEATURES = ["y_origin", "y_roll24", "y_roll168", "y_same_hour_last_week",
                  "city_origin", "wait_p50_origin", "missing_share24"]  # fmt: skip
CHOSEN = "cqr_by_horizon_segment"


def hour_period(hours: pd.Series) -> pd.Series:
    bins = pd.cut(hours, [-1, 5, 9, 15, 19, 23], labels=["night_0_5", "am_peak_6_9",
                  "midday_10_15", "pm_peak_16_19", "evening_20_23"])  # fmt: skip
    return bins.astype(str)


def stress_label(ts: pd.Series, settings: Settings) -> pd.Series:
    label = pd.Series("normal", index=ts.index)
    d = ts.dt.date
    for p in settings.stress_periods:
        label[(d >= p.start) & (d <= p.end)] = p.name
    return label


def week_label(ts: pd.Series) -> pd.Series:
    labels: pd.Series = ts.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    return labels


def _variants(
    q_cal: Array, q_test: Array, y_cal: Array, alpha: float, g_cal: pd.Series, g_test: pd.Series
) -> tuple[dict[str, Array], dict[str, Any]]:
    """Uncalibrated vs global CQR vs CQR per group; returns test intervals and the offsets used."""
    glob = cqr_offsets(y_cal, q_cal[:, 0], q_cal[:, 2], alpha)
    grouped = cqr_offsets(y_cal, q_cal[:, 0], q_cal[:, 2], alpha, g_cal)
    out = {
        "uncalibrated": np.maximum(q_test, 0),
        "cqr_global": apply_offsets(q_test, glob),
        CHOSEN: apply_offsets(q_test, grouped, g_test),
    }
    for q in out.values():
        validate(q[:, 0], q[:, 2])
    return out, {"global": glob[None], "by_group": {str(k): v for k, v in grouped.items()}}


def _slices(test: pd.DataFrame, variants: dict[str, Array], quantiles: tuple[float, float, float],
            by_list: list[list[str]]) -> pd.DataFrame:  # fmt: skip
    frames = []
    for name, q in variants.items():
        for by in by_list:
            e = evaluate(test, q, quantiles, by)
            e.insert(0, "slice_by", "+".join(by) if by else "all")
            e.insert(0, "variant", name)
            if by:
                e["slice"] = e[by].astype(str).agg("|".join, axis=1)
                e = e.drop(columns=by)
            frames.append(e)
    return pd.concat(frames, ignore_index=True)


def run_demand(settings: Settings, panel: pd.DataFrame, zones: pd.DataFrame) -> dict[str, Any]:
    cfg = settings.model
    df = build_features(panel, zones, cfg.horizons)
    df = df[df["target"].notna()].reset_index(drop=True)  # missing target hours are not zeros
    df["split"] = assign_split(df["target_date"], cfg)
    df["segment"] = volume_segment(df)
    zinfo = zones.set_index("LocationID")
    df["borough_name"] = df["zone"].map(zinfo["Borough"])
    df["service_zone"] = df["zone"].map(zinfo["service_zone"]).fillna("unknown")
    df["hour_period"] = hour_period(df["target_hour"])
    df["day_type"] = np.where(df["target_dow"] >= 5, "weekend", "weekday")
    df["stress"] = stress_label(df["target_time"], settings)
    df["week"] = week_label(df["target_time"])
    train, cal, test = (df[df["split"] == s] for s in ("train", "calib", "test"))
    if min(len(train), len(cal), len(test)) == 0:
        raise ValueError("a split is empty; check model.train_end / calib_end against the data")

    t0 = time.perf_counter()
    boosters = fit_quantiles(train[FEATURES], train["target"], cfg.quantiles, CATEGORICAL,
                             cfg.boosting_rounds, settings.seed)  # fmt: skip
    fit_s = time.perf_counter() - t0
    raw_cal, raw_test = predict(boosters, cal[FEATURES]), predict(boosters, test[FEATURES])
    crossing = {
        "calib": float(crossing_mask(raw_cal).mean()),
        "test": float(crossing_mask(raw_test).mean()),
    }
    q_cal, q_test = fix_crossing(raw_cal), fix_crossing(raw_test)  # clip to >= 0 after CQR
    alpha = 1 - (cfg.quantiles[2] - cfg.quantiles[0])
    y_cal, y_test = cal["target"].to_numpy(float), test["target"].to_numpy(float)
    g_cal = cal["horizon"].astype(str) + "|" + cal["segment"]
    g_test = test["horizon"].astype(str) + "|" + test["segment"]
    variants, offsets = _variants(q_cal, q_test, y_cal, alpha, g_cal, g_test)

    slices = _slices(test, variants, cfg.quantiles, [
        [], ["horizon"], ["segment"], ["borough_name"], ["service_zone"], ["hour_period"],
        ["day_type"], ["stress"], ["horizon", "segment"], ["zone"], ["week"],
    ])  # fmt: skip
    # Point baseline: both forecasts scored on exactly the same rows.
    seasonal = test["y_same_hour_last_week"].to_numpy(float)
    both = ~np.isnan(seasonal)
    point_baseline = {
        "rows": int(both.sum()),
        "rows_without_seasonal_value": int((~both).sum()),
        "seasonal_naive_mae": float(np.mean(np.abs(y_test[both] - seasonal[both]))),
        "model_median_mae": float(np.mean(np.abs(y_test[both] - variants[CHOSEN][both, 1]))),
    }

    # Monitoring: weekly windows over the test period (horizon 1 rows for drift, all for errors).
    q = variants[CHOSEN]
    pin_cal = float(
        np.mean(
            sum(pinball(y_cal, np.maximum(q_cal[:, i], 0), t) for i, t in enumerate(cfg.quantiles))
            / 3
        )
    )
    weekly = slices[(slices["variant"] == CHOSEN) & (slices["slice_by"] == "week")]
    weekly = weekly.rename(columns={"slice": "window"})[["window", "n", "coverage", "coverage_gap",
                                                         "mean_width", "pinball", "mae"]]  # fmt: skip
    raw_week = evaluate(test, variants["uncalibrated"], cfg.quantiles, ["week"]).set_index("week")
    weekly["pinball_ratio"] = weekly["window"].map(raw_week["pinball"] / pin_cal).to_numpy()
    h1 = df["horizon"] == min(cfg.horizons)
    drift = drift_by_window(
        df[h1], DRIFT_FEATURES, df.loc[h1, "week"], df.loc[h1, "split"] == "train"
    )
    drift = drift[drift["window"].isin(set(test["week"]))]
    weekly["max_psi"] = weekly["window"].map(drift.groupby("window")["psi"].max()).to_numpy()
    weekly["max_psi_feature"] = (
        weekly["window"]
        .map(drift.loc[drift.groupby("window")["psi"].idxmax()].set_index("window")["feature"])
        .to_numpy()
    )
    pw = panel.assign(week=week_label(panel["hour"]))
    weekly["missing_rate"] = (
        weekly["window"]
        .map(pw.groupby("week")["status"].apply(lambda s: (s == "no_data").mean()))
        .to_numpy()
    )
    score, flag = residual_anomalies(y_test, q, settings.monitoring.anomaly_width_multiple)
    anomalies = test.assign(lower=q[:, 0], median=q[:, 1], upper=q[:, 2], anomaly_score=score)[flag]
    anomalies = anomalies.assign(zone_name=anomalies["zone"].map(zinfo["Zone"]))
    weekly["anomaly_rate"] = (
        weekly["window"]
        .map(pd.Series(flag, index=test.index).groupby(test["week"]).mean())
        .to_numpy()
    )
    alert_list = alerts(weekly, settings.monitoring)
    triggers = retrain_triggers(alert_list, sorted(weekly["window"]), settings.monitoring)

    return {
        "rows": {s: int((df["split"] == s).sum()) for s in ("train", "calib", "test")},
        "fit_seconds": round(fit_s, 1),
        "crossing_rate_raw": crossing,
        "conformal_offsets": offsets,
        "point_baseline": point_baseline,
        "anomaly_forecasts": int(flag.sum()),
        "anomaly_zone_hours": int(test.loc[flag, ["target_time", "zone"]].drop_duplicates().shape[0]),
        "slices": slices,
        "weekly": weekly,
        "drift": drift,
        "alerts": alerts_frame(alert_list),
        "retrain_triggers": triggers,
        "anomalies": anomalies.sort_values("anomaly_score", ascending=False)[
            ["target_time", "zone", "zone_name", "borough_name", "horizon", "target", "lower",
             "median", "upper", "anomaly_score", "stress"]],
        "panel_missing_hours": int((panel["status"] == "no_data").sum()),
        "panel_dst_hours": int(panel["status"].str.startswith("dst").sum()),
        "zone_segments": df.groupby("zone")["segment"].first(),
    }  # fmt: skip


def run_wait(settings: Settings, panel: pd.DataFrame, zones: pd.DataFrame,
             waits: pd.DataFrame, segments: pd.Series) -> dict[str, Any]:  # fmt: skip
    """Trip-level wait quantiles, forecast from the hour before the request hour."""
    cfg = settings.model
    w = build_wait_features(panel, zones, waits)
    w["hour_period"] = hour_period(w["target_hour"])
    w["segment"] = w["zone"].map(segments).fillna("under_1_per_h")
    w["stress"] = stress_label(w["target_time"], settings)
    w["split"] = assign_split(w["target_time"].dt.date, cfg)
    w = w.rename(columns={"wait_s": "target"})
    train, cal, test = (w[w["split"] == s] for s in ("train", "calib", "test"))
    boosters = fit_quantiles(train[WAIT_FEATURES], train["target"], cfg.quantiles,
                             WAIT_CATEGORICAL, cfg.boosting_rounds, settings.seed)  # fmt: skip
    raw_cal, raw_test = (
        predict(boosters, cal[WAIT_FEATURES]),
        predict(boosters, test[WAIT_FEATURES]),
    )
    crossing = {
        "calib": float(crossing_mask(raw_cal).mean()),
        "test": float(crossing_mask(raw_test).mean()),
    }
    q_cal, q_test = fix_crossing(raw_cal), fix_crossing(raw_test)  # clip to >= 0 after CQR
    alpha = 1 - (cfg.quantiles[2] - cfg.quantiles[0])
    variants, offsets = _variants(q_cal, q_test, cal["target"].to_numpy(float), alpha,
                                  cal["license_name"], test["license_name"])  # fmt: skip
    variants = {("cqr_by_license" if k == CHOSEN else k): v for k, v in variants.items()}
    slices = _slices(test, variants, cfg.quantiles, [
        [], ["license_name"], ["borough_name"], ["hour_period"], ["segment"], ["stress"],
    ])  # fmt: skip
    return {
        "rows": {s: int((w["split"] == s).sum()) for s in ("train", "calib", "test")},
        "crossing_rate_raw": crossing,
        "conformal_offsets": offsets,
        "slices": slices,
    }


def model_version(settings: Settings) -> dict[str, Any]:
    from metropulse import __version__

    payload = {
        "config": settings.model.model_dump(mode="json"),
        "features": FEATURES,
        "wait_features": WAIT_FEATURES,
        "lightgbm": version("lightgbm"),
        "metropulse": __version__,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    return {"model_version": digest, **payload, "python": platform.python_version()}


def run(settings: Settings) -> dict[str, Any]:
    started = time.perf_counter()
    run_info = run_metadata(settings)  # at the start: describes the code that ran, not its outputs
    gold = settings.paths.data_dir / "gold" / settings.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    zones = pd.read_parquet(check("zones", gold / "zones.parquet"))
    waits = pd.read_parquet(check("wait_sample", gold / "wait_sample.parquet"))
    demand = run_demand(settings, panel, zones)
    wait = run_wait(settings, panel, zones, waits, demand.pop("zone_segments"))
    out = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "reliability"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("slices", "weekly", "drift", "alerts", "anomalies"):
        demand[name].to_csv(out / f"demand_{name}.csv", index=False)
    wait["slices"].to_csv(out / "wait_slices.csv", index=False)
    months = month_range(settings.data.start_month, settings.data.end_month)
    manifest = json.loads(
        (settings.paths.data_dir / "bronze" / "_manifest.json").read_text("utf-8")
    )
    summary = {
        "provenance": "actual",
        "profile": settings.profile,
        "version": model_version(settings),
        "data_files": {k: v["sha256"] for k, v in manifest["files"].items()
                       if k.endswith(".parquet") and any(m in k for m in months)},
        "splits": {"train_end": str(settings.model.train_end), "calib_end": str(settings.model.calib_end)},
        "demand": {k: v for k, v in demand.items() if not isinstance(v, pd.DataFrame)},
        "wait": {k: v for k, v in wait.items() if not isinstance(v, pd.DataFrame)},
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }  # fmt: skip
    summary["run"] = run_info
    write_json(out / "summary.json", summary)
    log("reliability.run", profile=settings.profile, seconds=summary["runtime_seconds"])
    write_observability_report(out, summary, demand, wait)
    return summary
