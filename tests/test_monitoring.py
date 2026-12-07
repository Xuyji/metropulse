import numpy as np
import pandas as pd
import pytest

from metropulse.config import load_settings
from metropulse.monitoring import alerts, psi, residual_anomalies, retrain_triggers

CFG = load_settings("small").monitoring


def test_psi_zero_for_same_distribution_and_large_for_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=50_000)
    assert psi(ref, rng.normal(size=50_000)) < 0.01
    assert psi(ref, rng.normal(loc=1.0, size=50_000)) > CFG.psi_alert


def test_psi_ignores_nan_and_handles_empty_and_constant() -> None:
    ref = np.array([1.0, 2.0, np.nan, 3.0] * 100)
    assert psi(ref, ref) < 1e-9
    assert np.isnan(psi(ref, np.array([np.nan])))
    const = np.zeros(100)
    assert psi(const, const) < 1e-9
    assert psi(const, np.ones(100)) > CFG.psi_alert


def test_residual_anomaly_scores_in_widths() -> None:
    q = np.array([[10.0, 15.0, 20.0]] * 3)
    y = np.array([15.0, 31.0, 0.0])  # inside, 1.1 widths above, 1.0 width below
    score, flag = residual_anomalies(y, q, 1.0)
    assert score.tolist() == pytest.approx([0.0, 1.1, 1.0])
    assert flag.tolist() == [False, True, False]  # strictly beyond the multiple


def test_zero_width_interval_scores_in_whole_trips() -> None:
    q = np.array([[5.0, 5.0, 5.0]])
    score, flag = residual_anomalies(np.array([7.0]), q, 1.0)
    assert score.tolist() == [2.0] and flag.tolist() == [True]  # width floored at 1 trip


def _weekly(**cols: list[float]) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    return pd.DataFrame({"window": [f"w{i}" for i in range(n)], **cols})


def test_alert_thresholds_are_strict_boundaries() -> None:
    t = CFG.coverage_tolerance
    w = _weekly(coverage_gap=[t, t + 0.001, -(t + 0.001)])
    kinds = [(a.window, a.kind) for a in alerts(w, CFG)]
    assert kinds == [("w1", "coverage"), ("w2", "coverage")]


def test_psi_warn_vs_alert_and_missing_and_pinball() -> None:
    w = _weekly(
        max_psi=[CFG.psi_warn + 0.01, CFG.psi_alert + 0.01, float("nan")],
        missing_rate=[0.0, CFG.missing_rate_alert + 0.001, 0.0],
        pinball_ratio=[1.0, 1.0, 1 + CFG.pinball_degradation_alert + 0.01],
    )
    got = {(a.window, a.kind, a.severity) for a in alerts(w, CFG)}
    assert got == {
        ("w0", "feature_drift", "warn"),
        ("w1", "feature_drift", "alert"),
        ("w1", "data_missing", "alert"),
        ("w2", "pinball_degradation", "alert"),
    }


def test_retrain_needs_consecutive_alert_windows() -> None:
    need = CFG.consecutive_windows_for_retrain
    assert need == 2
    gaps = [0.2, 0.0, 0.2, 0.2, 0.2]  # isolated breach, then a run
    w = _weekly(coverage_gap=gaps)
    trig = retrain_triggers(alerts(w, CFG), list(w["window"]), CFG)
    assert trig == [{"kind": "coverage", "fires_at_window": "w3", "consecutive_windows": 2}]


def test_warnings_never_trigger_retraining() -> None:
    w = _weekly(max_psi=[CFG.psi_warn + 0.01] * 5)
    assert retrain_triggers(alerts(w, CFG), list(w["window"]), CFG) == []
