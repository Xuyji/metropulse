"""Hierarchical reconciliation and graph features (Phase 1, ADR-0013)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metropulse.graph import weighted_features
from metropulse.hierarchy import (
    aggregate_panel,
    projection,
    shrink_covariance,
    summing_matrix,
    wls_structural,
)


def test_shrinkage_variance_matches_the_brute_force_formula() -> None:
    rng = np.random.default_rng(0)
    e = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4))
    w, lam = shrink_covariance(e, floor=0.0)
    ec = e - e.mean(axis=0)
    z = ec / np.sqrt((ec**2).mean(axis=0))
    t = len(z)
    prods = np.einsum("ti,tj->ijt", z, z)
    var_r = t / (t - 1) ** 3 * ((prods - prods.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)
    corr = prods.mean(axis=2)
    off = ~np.eye(4, dtype=bool)
    expect = np.clip(var_r[off].sum() / (corr[off] ** 2).sum(), 0, 1)
    assert lam == pytest.approx(expect)
    assert np.allclose(w, w.T) and np.all(np.linalg.eigvalsh(w) > 0)


def test_reconciliation_is_coherent_and_keeps_coherent_forecasts() -> None:
    s = summing_matrix(pd.Series(["A", "A", "B"]), ["A", "B"])
    assert s.shape == (6, 3) and (s[0] == 1).all()
    rng = np.random.default_rng(1)
    w, _ = shrink_covariance(rng.normal(size=(40, 6)))
    for p in (projection(s, w), projection(s, wls_structural(s))):
        y_hat = rng.normal(size=6)
        y = p @ y_hat
        assert y[0] == pytest.approx(y[3:].sum()) and y[1] == pytest.approx(y[3:5].sum())
        bottom = rng.normal(size=3)
        assert np.allclose(p @ (s @ bottom), s @ bottom)  # already coherent: unchanged


def test_aggregate_panel_sums_ok_hours_and_keeps_missing_missing() -> None:
    hours = pd.date_range("2024-01-01", periods=2, freq="h")
    panel = pd.DataFrame({"zone": [1, 2, 3] * 2, "hour": np.repeat(hours, 3),
                          "status": ["ok"] * 3 + ["no_data"] * 3, "trips": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan]})  # fmt: skip
    zones = pd.DataFrame({"LocationID": [1, 2, 3], "Borough": ["A", "A", "B"]})
    agg, table = aggregate_panel(panel, zones, "borough")
    ok = agg[agg["hour"] == hours[0]].set_index("zone")["trips"]
    assert ok.to_dict() == {1: 3.0, 2: 3.0} and list(table["Borough"]) == ["A", "B"]
    assert agg[agg["hour"] == hours[1]]["trips"].isna().all()
    city, _ = aggregate_panel(panel, zones, "city")
    assert city.loc[city["hour"] == hours[0], "trips"].iloc[0] == 6.0


def test_weighted_features_use_weights_and_skip_missing_neighbours() -> None:
    hours = pd.date_range("2024-01-01", periods=1, freq="h")
    trips = np.arange(1, 264, dtype=float)
    trips[2] = np.nan  # zone 3 has no data
    panel = pd.DataFrame({"zone": range(1, 264), "hour": hours[0], "status": "ok", "trips": trips})
    w = np.zeros((263, 263))
    w[0, 1], w[0, 2], w[0, 3] = 0.5, 0.25, 0.25  # zone 1 fed by zones 2, 3, 4
    up = weighted_features(panel, w, "up").set_index("zone")["up_y_origin"].to_numpy(float)
    assert up[0] == pytest.approx((0.5 * 2 + 0.25 * 4) / 0.75)
    assert np.isnan(up[4])  # zone 5: no upstream weight at all
