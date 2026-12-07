"""Observability report (Markdown) from a reliability run. Every number comes from the run's own tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

METRICS = ["n", "coverage", "below", "above", "mean_width", "interval_score", "pinball", "mae"]


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_none_\n"
    cells = df.astype(object).map(lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(r) + " |" for r in cells.to_numpy().tolist()]
    return "\n".join([head, sep, *rows]) + "\n"


def _pick(slices: pd.DataFrame, by: str, variants: list[str]) -> pd.DataFrame:
    s = slices[(slices["slice_by"] == by) & slices["variant"].isin(variants)]
    return s[["variant", "slice", *METRICS, "coverage_gap"]]


def write_observability_report(out: Path, summary: dict[str, Any], demand: dict[str, Any],
                               wait: dict[str, Any]) -> Path:  # fmt: skip
    wh_path = out.parent / "warehouse_run.json"
    wh = json.loads(wh_path.read_text("utf-8")) if wh_path.exists() else {}
    d, ds = summary["demand"], demand["slices"]
    v = summary["version"]
    both = ["uncalibrated", "cqr_by_horizon_segment"]
    lines = [
        f"# MetroPulse observability report: profile `{summary['profile']}`",
        "",
        "**Provenance: actual** (public TLC HVFHV records; historical replay, not a live feed).",
        "Coverage numbers below are *observed* on a later test period. No coverage guarantee is",
        "claimed: conformal guarantees assume exchangeability, which hourly demand under drift violates.",
        "",
        "## Model version",
        f"- model_version `{v['model_version']}` (hash of model config, feature lists, library versions)",
        f"- lightgbm {v['lightgbm']}, python {v['python']}, metropulse {v['metropulse']}",
        f"- splits by target date: train <= {summary['splits']['train_end']} < calib <= "
        f"{summary['splits']['calib_end']} < test",
        f"- rows (demand): {d['rows']}; rows (wait trips): {summary['wait']['rows']}",
        f"- run time {summary['runtime_seconds']} s (demand fit {d['fit_seconds']} s)",
        "",
        "## Data quality",
        f"- input trips {wh.get('input_rows', 'n/a')}, rejected {wh.get('rejected_rows', 'n/a')}"
        f" (unknown pickup zone or hour); warehouse build {wh.get('runtime_seconds', 'n/a')} s",
        f"- panel zone-hours with missing data: {d['panel_missing_hours']}; DST-labeled zone-hours"
        f" excluded from modeling: {d['panel_dst_hours']}",
        "",
        md_table(pd.DataFrame(wh.get("monthly", []))),
        "## Demand forecast: calibrated vs uncalibrated (test period)",
        f"Raw quantile crossing rate before correction: calib {d['crossing_rate_raw']['calib']:.4f},"
        f" test {d['crossing_rate_raw']['test']:.4f} (fixed by monotone rearrangement).",
        f"Point forecast on the same {d['point_baseline']['rows']} test rows: model median MAE"
        f" {d['point_baseline']['model_median_mae']:.3f} vs seasonal naive (same hour last week)"
        f" {d['point_baseline']['seasonal_naive_mae']:.3f}"
        f" ({d['point_baseline']['rows_without_seasonal_value']} rows lacked a seasonal value).",
        "",
        md_table(_pick(ds, "all", ["uncalibrated", "cqr_global", "cqr_by_horizon_segment"])),
        "### By horizon", md_table(_pick(ds, "horizon", both)),
        "### By volume segment (zone mean trips/hour in training)", md_table(_pick(ds, "segment", both)),
        "### By borough", md_table(_pick(ds, "borough_name", both)),
        "### By service zone", md_table(_pick(ds, "service_zone", both)),
        "### By hour of day", md_table(_pick(ds, "hour_period", both)),
        "### Stress periods vs normal days", md_table(_pick(ds, "stress", both)),
        "## Weekly monitoring (chosen variant: cqr_by_horizon_segment)",
        md_table(demand["weekly"]),
        "## Alerts", md_table(demand["alerts"]),
        "## Retraining triggers",
        md_table(pd.DataFrame(summary["demand"]["retrain_triggers"])),
        f"## Largest residual anomalies (top 15 of {d['anomaly_forecasts']} flagged forecasts,"
        f" {d['anomaly_zone_hours']} distinct zone-hours; a zone-hour can be flagged at both horizons)",
        md_table(demand["anomalies"].head(15)),
        "Anomalies are candidates for review, not confirmed incidents.",
        "",
        "## Wait time (request to pickup, completed trips with valid timestamps)",
        f"Crossing rate raw: {summary['wait']['crossing_rate_raw']}",
        md_table(_pick(wait["slices"], "all", ["uncalibrated", "cqr_global", "cqr_by_license"])),
        "### By platform license", md_table(_pick(wait["slices"], "license_name", ["uncalibrated", "cqr_by_license"])),
        "### By borough", md_table(_pick(wait["slices"], "borough_name", ["uncalibrated", "cqr_by_license"])),
        "### Stress periods", md_table(_pick(wait["slices"], "stress", ["uncalibrated", "cqr_by_license"])),
        "Wait times exist only for completed trips: riders who gave up are absent, so these",
        "distributions are conditional on completion and likely biased low when service is scarce.",
    ]  # fmt: skip
    path = out / "observability.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
