"""Phase 6 statistics and threshold calibration (ADR-0018)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from metropulse import drift

rng = np.random.default_rng(0)


def test_divergences_are_zero_for_identical_samples_and_grow_with_a_shift() -> None:
    a = rng.normal(0, 1, 20_000)
    b = rng.normal(0, 1, 20_000)
    for name, fn in drift.STATISTICS.items():
        same, shifted, far = fn(a, b), fn(a, b + 0.5), fn(a, b + 2.0)
        assert same < shifted < far, name
    assert drift.wasserstein(a, a + 1.0) == pytest.approx(1.0, rel=0.02)  # in reference sds
    assert drift.js(a, a) == pytest.approx(0.0, abs=1e-9)
    assert drift.js(a, a + 100) <= 1.0  # bounded (base 2)
    assert np.isnan(drift.ks(np.array([np.nan]), a))


def test_robust_z_uses_median_and_mad() -> None:
    cal = np.array([1.0, 2, 3, 4, 100])  # one outlier barely moves median / MAD
    z = drift.robust_z(np.array([3.0, 4.4826]), cal)
    assert z[0] == pytest.approx(0.0) and z[1] == pytest.approx(1.0)
    assert drift.robust_z(np.array([1.0, 2]), np.array([1.0, 1, 1]))[1] > 1e6  # constant history


def test_gumbel_threshold_matches_the_alert_budget_on_maxima() -> None:
    maxima = rng.normal(size=(5_000, 9)).max(axis=1)  # weekly max over 9 features, null
    thr = drift.gumbel_threshold(maxima[:43], 1 / 26)  # what 43 calibration weeks give
    fresh = rng.normal(size=(200_000, 9)).max(axis=1)
    rate = float((fresh > thr).mean())
    assert 1 / 26 / 3 < rate < 1 / 26 * 3  # right order despite 43 weeks of calibration
    big = drift.gumbel_threshold(maxima, 1 / 26)
    # quartile fit: at or below the budget (conservative when the true maxima have a lighter
    # tail than a Gumbel, as maxima of normals do), never wildly off
    assert 1 / 26 / 3 < float((fresh > big).mean()) <= 1 / 26


def test_gumbel_threshold_is_not_dragged_up_by_one_unusual_calibration_week() -> None:
    m = rng.normal(size=(43, 9)).max(axis=1)
    spiked = m.copy()
    spiked[10] = 15.0  # a holiday week or a real 2024 event
    assert drift.gumbel_threshold(spiked, 1 / 26) < drift.gumbel_threshold(m, 1 / 26) * 1.15


def test_robust_z_falls_back_to_sd_then_floor_instead_of_exploding() -> None:
    blip = np.zeros(43)
    blip[5] = 1 / 168  # missing share: zero except one daylight-saving week
    z = drift.robust_z(np.array([1 / 168, 0.05]), blip)
    assert z[0] < 10 and z[1] > z[0]  # MAD = 0: standard deviation, so the blip is moderate
    flat = drift.robust_z(np.array([0.0, 2e-5]), np.zeros(43), floor=2e-5)
    assert flat.tolist() == [0.0, 1.0]  # constant history: one resolution step = 1


def test_cusum_detects_a_mean_shift_and_restarts() -> None:
    z = np.zeros(100)
    assert drift.cusum_alarms(z, 0.5, 4.0) == []
    z[50:] = 1.5
    alarms = drift.cusum_alarms(z, 0.5, 4.0)
    assert alarms[0] == 54  # 1.0 per day above k: crosses 4 on the 5th day
    assert len(alarms) > 1  # restarted after the first alarm
    assert drift.cusum_alarms(-z, 0.5, 4.0)[0] == 54  # two-sided
    assert drift.cusum_alarms(np.r_[np.nan, z], 0.5, 4.0)[0] == 55  # NaN days add nothing
    path = drift.cusum_path(z, 0.5, 4.0)  # the charted statistic is the one that alarms
    above = np.flatnonzero(path > 4.0)
    assert above.tolist() == alarms and path.max() < 4.0 + 1.0 + 1e-9


def test_cusum_limit_hits_the_target_run_length_and_respects_autocorrelation() -> None:
    iid = rng.normal(size=600)
    h, arl = drift.cusum_limit(iid, 0.5, 182, seed=1)
    fresh = rng.normal(size=400_000)
    realised = len(fresh) / len(drift.cusum_alarms(fresh, 0.5, h))
    assert 182 / 2 < realised < 182 * 3 and arl >= 182
    ar = np.zeros(600)
    for t in range(1, 600):
        ar[t] = 0.7 * ar[t - 1] + rng.normal() * np.sqrt(1 - 0.49)  # same variance, dependent
    h_ar, _ = drift.cusum_limit(ar, 0.5, 182, seed=1)
    assert h_ar > h  # dependence makes runs longer: a wider limit is needed


def test_changepoint_pvalue_separates_stable_and_shifted_series() -> None:
    stable = rng.normal(size=300)
    shifted = np.r_[rng.normal(size=150), rng.normal(1.0, 1, 150)]
    assert drift.changepoint_pvalue(stable, reps=499, seed=2) > 0.05
    assert drift.changepoint_pvalue(shifted, reps=499, seed=2) < 0.01


def test_one_sided_p() -> None:
    assert drift.one_sided_p(np.array([1.6448536]), 0.0, 1.0)[0] == pytest.approx(0.05)
    assert drift.one_sided_p(np.array([3.0]), 1.0, 2.0)[0] == pytest.approx(stats.norm.sf(1.0))
