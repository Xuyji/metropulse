"""Development-period experiments: helpers, leakage guard, and an end-to-end run on synthetic data."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from metropulse.config import Settings
from metropulse.experiments import (
    _poisson_mad,
    choose_interval_method,
    dev_frames,
    neighbor_matrix,
    run_experiments,
    spatial_features,
    zone_shares,
)
from metropulse.study import run_study
from test_research import study_settings, synthetic_panel  # noqa: F401  (module-scoped fixture)


def _geojson(n: int = 6) -> dict[str, Any]:
    feats = []
    for z in range(1, n + 1):
        x, y = -74.0 + 0.01 * z, 40.7 + 0.002 * z * z
        ring = [[x, y], [x + 0.005, y], [x + 0.005, y + 0.005], [x, y + 0.005], [x, y]]
        feats.append({"type": "Feature", "properties": {"LocationID": z},
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})  # fmt: skip
    return {"type": "FeatureCollection", "features": feats}


def test_poisson_mad_matches_the_exact_sum() -> None:
    for mu in (0.3, 1.0, 3.7, 25.0):
        k = np.arange(0, 400)
        exact = float(np.sum(np.abs(k - mu) * stats.poisson.pmf(k, mu)))
        assert _poisson_mad(np.array([mu]))[0] == pytest.approx(exact, rel=1e-9)
    assert _poisson_mad(np.array([0.0]))[0] == 0.0


def test_neighbors_exclude_self_and_cap_k() -> None:
    from metropulse.experiments import zone_centroids

    w = neighbor_matrix(zone_centroids(_geojson(4)), [1, 2, 3, 4], k=6)
    assert np.allclose(np.diag(w), 0) and np.allclose(w.sum(axis=1), 1.0)
    assert ((w > 0).sum(axis=1) == 3).all()  # k capped at the 3 other zones


def test_spatial_features_ignore_missing_neighbours() -> None:
    hours = pd.date_range("2023-01-01", periods=3, freq="h")
    panel = pd.DataFrame({"zone": np.repeat([1, 2, 3], 3), "hour": np.tile(hours, 3), "status": "ok",
                          "trips": [1.0, 2, 3, 10, 20, np.nan, 100, 200, 300]})  # fmt: skip
    w = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    f = spatial_features(panel, w, [1, 2, 3]).set_index(["origin", "zone"])["nb_y_origin"]
    assert f[(hours[0], 1)] == pytest.approx(55.0)
    assert f[(hours[2], 1)] == pytest.approx(300.0)  # zone 2 missing at that hour: not a zero


def test_zone_shares_sum_to_one_within_borough() -> None:
    panel = synthetic_panel()
    zones = pd.DataFrame({"LocationID": range(1, 7), "Borough": ["A", "B"] * 3})
    s = zone_shares(panel, zones).dropna()
    s["borough"] = s["zone"].map(zones.set_index("LocationID")["Borough"])
    sums = s.groupby(["origin", "borough"])["share"].sum()
    assert np.allclose(sums[sums > 0], 1.0)


def test_experiment_inputs_never_include_the_test_period(study_settings: Settings) -> None:  # noqa: F811
    panel, _ = dev_frames(study_settings)
    r = study_settings.research
    assert r is not None
    assert panel["hour"].max() < pd.Timestamp(r.dev_end) + pd.Timedelta(days=1)


def test_interval_rule_needs_every_condition() -> None:
    def summary(score: float, hol: float, all_: float) -> list[dict[str, Any]]:
        return [{"method": m, "slice": sl, "coverage": c, "mean_interval_score": s}
                for m, (s, h, a) in {"static": (10.0, 0.70, 0.80), "holiday_aware": (score, hol, all_),
                                     "recent_month": (11.0, 0.75, 0.80), "poisson_scaled": (12.0, 0.70, 0.80)}.items()
                for sl, c in (("all", a), ("near holiday", h))]  # fmt: skip

    assert choose_interval_method(pd.DataFrame(summary(9.0, 0.76, 0.80))) == "holiday_aware"
    assert (
        choose_interval_method(pd.DataFrame(summary(9.0, 0.66, 0.80))) == "static"
    )  # holidays worse
    assert (
        choose_interval_method(pd.DataFrame(summary(9.0, 0.76, 0.84))) == "static"
    )  # overall drifts


def test_experiments_run_end_to_end_on_development_data(study_settings: Settings) -> None:  # noqa: F811
    run_study(study_settings, ("tune", "cv"), track=False)  # caches the CV predictions they reuse
    summary = run_experiments(study_settings, _geojson())
    out = study_settings.paths.reports_dir / "generated" / "actual" / "small" / "experiments"
    point = pd.read_csv(out / "low_volume_point.csv")
    assert {"lgb_tuned", "lgb_poisson", "lgb_spatial", "middle_out", "negbin_glm"} <= set(
        point["model"]
    )
    assert (point["poisson_noise_mae_floor"] >= 0).all()
    comps = pd.read_csv(out / "low_volume_comparisons.csv")
    assert np.allclose(comps["family_alpha"], 0.05 / 12)
    intervals = pd.read_csv(out / "interval_calibration_summary.csv")
    assert set(intervals["method"]) == {"static", "holiday_aware", "recent_month", "poisson_scaled"}
    assert intervals["coverage"].between(0, 1).all()
    stored = json.loads((out / "summary.json").read_text("utf-8"))
    assert stored["test_period_used"] is False and summary["intervals"]["chosen"] in set(
        intervals["method"]
    )
