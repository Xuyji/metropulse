"""Drift, residual anomalies, alerts, and retraining triggers. Thresholds: docs/monitoring.md."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from metropulse.config import MonitoringConfig
from metropulse.intervals import Array


def psi(reference: Array, current: Array, bins: int = 10) -> float:
    """Population Stability Index with reference-quantile bins. NaNs are dropped (missingness is
    monitored separately). Returns NaN if either side is empty."""
    ref, cur = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference: compare share equal to that constant
        p, q = np.array([1.0, 0.0]), np.array([np.mean(cur == ref[0]), np.mean(cur != ref[0])])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    eps = 1e-4
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_by_window(
    df: pd.DataFrame, features: list[str], window: pd.Series, reference_mask: pd.Series
) -> pd.DataFrame:
    """PSI of each feature in each window against the reference (training) rows."""
    ref = df.loc[reference_mask]
    rows = []
    for w, part in df.loc[~reference_mask].groupby(window[~reference_mask]):
        for f in features:
            rows.append({
                "window": w, "feature": f,
                "psi": psi(ref[f].to_numpy(dtype=float), part[f].to_numpy(dtype=float)),
                "missing_share": float(part[f].isna().mean()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def residual_anomalies(
    y: Array, q: Array, width_multiple: float
) -> tuple[Array, npt.NDArray[np.bool_]]:
    """Exceedance beyond the calibrated interval in units of interval width (>= 1 trip).
    Flag when it is larger than width_multiple. Returns (score, flag)."""
    width = np.maximum(q[:, 2] - q[:, 0], 1.0)
    excess = np.maximum(np.maximum(q[:, 0] - y, y - q[:, 2]), 0.0)
    score = excess / width
    return score, score > width_multiple


@dataclass(frozen=True)
class Alert:
    window: str
    kind: str
    value: float
    threshold: float
    severity: str


def alerts(window_metrics: pd.DataFrame, cfg: MonitoringConfig) -> list[Alert]:
    """Evaluate per-window metrics. Expected columns: window, coverage_gap, pinball_ratio,
    max_psi, missing_rate. Missing columns are simply not checked."""
    out: list[Alert] = []
    for rec in window_metrics.to_dict("records"):
        w = str(rec["window"])
        # NaN compares False everywhere below, so a missing metric never alerts.
        get = {k: float(rec.get(k, np.nan)) for k in
               ("coverage_gap", "pinball_ratio", "max_psi", "missing_rate")}  # fmt: skip
        if abs(get["coverage_gap"]) > cfg.coverage_tolerance:
            out.append(Alert(w, "coverage", get["coverage_gap"], cfg.coverage_tolerance, "alert"))
        if get["pinball_ratio"] - 1 > cfg.pinball_degradation_alert:
            out.append(Alert(w, "pinball_degradation", get["pinball_ratio"] - 1,
                             cfg.pinball_degradation_alert, "alert"))  # fmt: skip
        if get["max_psi"] > cfg.psi_alert:
            out.append(Alert(w, "feature_drift", get["max_psi"], cfg.psi_alert, "alert"))
        elif get["max_psi"] > cfg.psi_warn:
            out.append(Alert(w, "feature_drift", get["max_psi"], cfg.psi_warn, "warn"))
        if get["missing_rate"] > cfg.missing_rate_alert:
            out.append(
                Alert(w, "data_missing", get["missing_rate"], cfg.missing_rate_alert, "alert")
            )
    return out


def retrain_triggers(
    alert_list: list[Alert], windows: list[str], cfg: MonitoringConfig
) -> list[dict[str, object]]:
    """A trigger fires when the same alert kind (severity 'alert') holds for
    `consecutive_windows_for_retrain` consecutive windows. Warnings never trigger."""
    need = cfg.consecutive_windows_for_retrain
    hit = {(a.kind, a.window) for a in alert_list if a.severity == "alert"}
    fired = []
    for kind in sorted({k for k, _ in hit}):
        run = 0
        for w in windows:
            run = run + 1 if (kind, w) in hit else 0
            if run == need:
                fired.append({"kind": kind, "fires_at_window": w, "consecutive_windows": need})
                break
    return fired


def alerts_frame(alert_list: list[Alert]) -> pd.DataFrame:
    return pd.DataFrame([asdict(a) for a in alert_list],
                        columns=["window", "kind", "value", "threshold", "severity"])  # fmt: skip
