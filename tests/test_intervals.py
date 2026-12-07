import math

import numpy as np
import pandas as pd
import pytest

from metropulse.intervals import (
    InvalidIntervalError,
    apply_offsets,
    conformal_quantile,
    cqr_offsets,
    crossing_mask,
    evaluate,
    fix_crossing,
    interval_score,
    pinball,
    validate,
)


def test_crossing_detected_and_fixed() -> None:
    q = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 4.0], [1.0, 5.0, 4.0]])
    assert crossing_mask(q).tolist() == [False, True, True]
    fixed = fix_crossing(q)
    assert not crossing_mask(fixed).any()
    assert fixed[1].tolist() == [2.0, 3.0, 4.0]


def test_rearrangement_never_increases_pinball() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    q = rng.normal(size=(2000, 3))  # badly crossed on purpose
    taus = (0.1, 0.5, 0.9)
    before = sum(pinball(y, q[:, i], t).mean() for i, t in enumerate(taus))
    after = sum(pinball(y, fix_crossing(q)[:, i], t).mean() for i, t in enumerate(taus))
    assert after <= before + 1e-12


def test_conformal_quantile_finite_sample_rank() -> None:
    scores = np.arange(1.0, 11.0)  # n = 10
    # ceil(11 * 0.8) / 10 = 0.9 -> 9th smallest with method "higher"
    assert conformal_quantile(scores, 0.2) == 9.0
    assert math.isinf(conformal_quantile(scores[:3], 0.1))  # too few points for 90%
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.2)


def test_cqr_reaches_nominal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(1)
    n = 20000
    y_cal, y_test = rng.normal(size=n), rng.normal(size=n)
    narrow = np.column_stack([np.full(n, -0.5), np.zeros(n), np.full(n, 0.5)])  # under-covers
    off = cqr_offsets(y_cal, narrow[:, 0], narrow[:, 2], alpha=0.2)
    q = apply_offsets(narrow, off, floor=-np.inf)
    cov = np.mean((y_test >= q[:, 0]) & (y_test <= q[:, 2]))
    raw_cov = np.mean((y_test >= -0.5) & (y_test <= 0.5))
    assert raw_cov < 0.45
    assert abs(cov - 0.8) < 0.015


def test_cqr_narrows_overwide_intervals() -> None:
    rng = np.random.default_rng(2)
    y = rng.normal(size=5000)
    wide = np.column_stack([np.full(5000, -5.0), np.zeros(5000), np.full(5000, 5.0)])
    off = cqr_offsets(y, wide[:, 0], wide[:, 2], alpha=0.2)
    assert off[None] < 0
    q = apply_offsets(wide, off, floor=-np.inf)
    assert (q[:, 2] - q[:, 0]).mean() < 10


def test_grouped_offsets_and_unseen_group_is_conservative() -> None:
    y = np.array([0.0, 10.0, 0.0, 10.0])
    lo, hi = np.zeros(4), np.ones(4)
    g = pd.Series(["a", "b", "a", "b"])
    off = cqr_offsets(y, lo, hi, 0.5, g)
    assert off["b"] > off["a"]
    q = np.column_stack([lo, lo, hi])[:2]
    out = apply_offsets(q, off, pd.Series(["a", "zzz"]))
    assert out[1, 2] == 1 + off["b"]  # unseen group gets the widest offset


def test_tiny_group_falls_back_to_global_offset() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(size=1001)
    lo, hi = np.full(1001, -0.5), np.full(1001, 0.5)
    g = pd.Series(["big"] * 1000 + ["tiny"])  # 1 row cannot support an 80% conformal quantile
    off = cqr_offsets(y, lo, hi, 0.2, g)
    glob = cqr_offsets(y, lo, hi, 0.2)[None]
    assert off["tiny"] == glob and math.isfinite(off["big"])


def test_infinite_bounds_rejected() -> None:
    with pytest.raises(InvalidIntervalError):
        validate(np.array([0.0]), np.array([np.inf]))


def test_offsets_keep_order_and_floor() -> None:
    q = np.array([[0.5, 1.0, 1.5]])
    out = apply_offsets(q, {None: -2.0})  # large narrowing would cross
    assert not crossing_mask(out).any()
    assert (out >= 0).all()


@pytest.mark.parametrize(("lo", "hi"), [([0.0, np.nan], [1.0, 1.0]), ([2.0, 0.0], [1.0, 1.0])])
def test_invalid_intervals_rejected(lo: list[float], hi: list[float]) -> None:
    with pytest.raises(InvalidIntervalError):
        validate(np.array(lo), np.array(hi))


def test_interval_score_and_evaluate() -> None:
    y = np.array([0.0, 5.0, 20.0])
    lo, hi = np.full(3, 2.0), np.full(3, 10.0)
    s = interval_score(y, lo, hi, 0.2)
    assert s.tolist() == [8 + 10 * 2, 8.0, 8 + 10 * 10]
    df = pd.DataFrame({"target": y, "g": ["x", "x", "y"]})
    q = np.column_stack([lo, np.full(3, 5.0), hi])
    e = evaluate(df, q, (0.1, 0.5, 0.9), ["g"]).set_index("g")
    assert e.loc["x", "coverage"] == 0.5
    assert e.loc["y", "above"] == 1.0
    assert e.loc["x", "nominal"] == pytest.approx(0.8)
