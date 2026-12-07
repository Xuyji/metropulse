"""Unit tests for UI helpers and the serving band (no Streamlit runtime needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metropulse.serving import interval_calibration
from metropulse.ui.maps import prepare_features, quantile_bins, table_rows
from metropulse.ui.theme import badge_html

EVIL = '<img src=x onerror="alert(1)">'


def _gj() -> dict[str, object]:
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"LocationID": 1, "zone": EVIL, "borough": "Queens & Co"},
         "geometry": {"type": "MultiPolygon", "coordinates": []}},
        {"type": "Feature", "properties": {"LocationID": 2, "zone": "Zone 2", "borough": "Bronx"},
         "geometry": {"type": "MultiPolygon", "coordinates": []}}]}  # fmt: skip


def test_tooltip_names_are_html_escaped_but_tables_keep_raw_text() -> None:
    gj = prepare_features(_gj(), {1: 12.5, 2: None}, [0.0, 10.0, 20.0], "{:,.1f}")
    p = gj["features"][0]["properties"]
    assert "<img" not in p["zone_html"] and "&lt;img" in p["zone_html"]
    assert p["borough_html"] == "Queens &amp; Co"
    rows = table_rows(gj, "Trips")
    assert rows[0]["Zone"] == EVIL  # tables are text, not HTML: no escaping artefacts
    assert rows[0]["Trips"] == 12.5 and isinstance(
        rows[0]["Trips"], float
    )  # numeric -> sorts numerically
    assert rows[1]["Trips"] is None and gj["features"][1]["properties"]["value"] == "no data"


def test_badge_escapes_sources_from_the_api() -> None:
    out = badge_html("historical", [EVIL])
    assert "<img" not in out and "&lt;img" in out and "Historical observation" in out


def test_shared_edges_make_colours_comparable() -> None:
    edges = quantile_bins([0, 5, 10, 100, 1000])
    a = prepare_features(_gj(), {1: 100.0, 2: 0.0}, edges, "{}")
    b = prepare_features(_gj(), {1: 100.0, 2: 5.0}, edges, "{}")
    assert a["features"][0]["properties"]["fill"] == b["features"][0]["properties"]["fill"]


def test_interval_band_uses_target_minus_prediction_residuals() -> None:
    rng = np.random.default_rng(0)
    resid = rng.exponential(5.0, 20_000)  # right-skewed: under-prediction is common, large
    cv = pd.DataFrame({"horizon": 1, "segment": "s", "lgb_tuned": 50.0, "target": 50.0 + resid})
    final = pd.DataFrame(
        {"zone": [1], "horizon": [1], "segment": ["s"], "target": [60.0], "lgb_tuned": [50.0]}
    )
    out, cal = interval_calibration(cv, final)
    q10, q90 = np.quantile(resid, [0.1, 0.9])
    assert out["lo"].iloc[0] == pytest.approx(
        50 + q10, rel=1e-5
    )  # a mirrored band would give 50 - q90
    assert out["hi"].iloc[0] == pytest.approx(50 + q90, rel=1e-5)
    assert cal["observed_coverage_final"] == 1.0  # 60 lies inside [50 + 0.5, 50 + 11.5]
