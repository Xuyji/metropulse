"""The static dashboard: escaping, provenance labels, and a full build from minimal inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from metropulse.config import Settings
from metropulse.site import build_site, choropleth, hbars, interval_plot


def _geo() -> dict[str, Any]:
    feats = []
    for z in range(1, 4):
        x = -74.0 + 0.02 * z
        ring = [[x, 40.7], [x + 0.01, 40.7], [x + 0.01, 40.71], [x, 40.71], [x, 40.7]]
        name = (
            "</script><script>alert(1)</script>" if z == 1 else f"Z<{z}>"
        )  # zone names are external data
        feats.append({"type": "Feature", "properties": {"LocationID": z, "zone": name, "borough": "B"},
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})  # fmt: skip
    return {"type": "FeatureCollection", "features": feats}


def test_chart_text_is_escaped_and_missing_zones_are_hatched() -> None:
    svg = hbars([("<script>", 1.0, "tip & <b>")], str)
    assert "<script>" not in svg and "&lt;script&gt;" in svg and "tip &amp; &lt;b&gt;" in svg
    m = choropleth(_geo(), {1: 1.0, 2: 2.0}, str, "t")
    assert m.count('fill="url(#hatch)"') == 1 and "Z&lt;3&gt;" in m


def test_interval_plot_clamps_to_axis() -> None:
    row = {
        "label": "a",
        "ratio": 2.0,
        "ci_low": 1.9,
        "ci_high": 2.1,
        "fw_ci_low": 1.8,
        "fw_ci_high": 2.2,
    }
    svg = interval_plot([row], width=640, lo=0.5, hi=1.2)
    assert 'cx="620.0"' in svg  # right edge (330 label + 290 plot): off-scale values sit on it


def _write_bands(s: Settings) -> None:
    """Zone 1's band misses three hours in four; zone 2's always holds."""
    out = s.paths.reports_dir / "generated" / "actual" / "extended" / "phase4"
    out.mkdir(parents=True)
    pd.DataFrame({"zone": [1, 2], "mean_trips": [9.0, 1.0], "rows": [4, 4], "cov_80": [0.25, 1.0],
                  "cov_80_1h": [0.25, 1.0]}).to_csv(out / "zone_coverage.csv", index=False)  # fmt: skip
    work = s.paths.data_dir / "gold" / "extended" / "phase4"
    work.mkdir(parents=True, exist_ok=True)
    hours = pd.date_range("2025-03-03", periods=4, freq="h")
    pd.concat([
        pd.DataFrame({"zone": z, "target_time": hours, "target": y, "pred": 5.0, "lo": 4.0, "hi": 6.0})
        for z, y in ((1, [5.0, 9.0, 9.0, 9.0]), (2, [5.0, 5.0, 5.0, np.nan]))
    ]).to_parquet(work / "bands_1h.parquet")  # fmt: skip


def test_build_site_from_minimal_results(app_settings: Settings, tmp_path: Path) -> None:
    s = app_settings.model_copy(
        update={
            "paths": app_settings.paths.model_copy(update={"reports_dir": tmp_path / "reports"})
        }
    )
    res = s.paths.reports_dir / "generated" / "actual" / s.profile / "research"
    res.mkdir(parents=True)
    models = ["seasonal_naive", "hist_median_4wk", "negbin_glm", "lgb_tuned"]
    pd.DataFrame([{"model": m, "horizon": h, "n": 10, "mae": 1.0 + i, "wape": 0.1 + 0.01 * i}
                  for i, m in enumerate(models) for h in (1, 6, 24)]).to_csv(res / "final_horizon.csv", index=False)  # fmt: skip
    pd.DataFrame([{"horizon": "all", "model": "lgb_tuned", "reference": r, "ratio": 0.7, "ci_low": 0.65,
                   "ci_high": 0.75, "fw_ci_low": 0.6, "fw_ci_high": 0.8} for r in ("seasonal_naive", "negbin_glm")]
                 ).to_csv(res / "final_comparisons.csv", index=False)  # fmt: skip
    pd.DataFrame([{"segment": sg, "model": "lgb_tuned", "n": 5, "mae": 1.0, "wape": 0.2}
                  for sg in ("over_50_per_h", "under_1_per_h")]).to_csv(res / "final_segment.csv", index=False)  # fmt: skip
    pd.DataFrame([{"stress": st, "model": m, "wape": 0.1} for st in ("normal", "thanksgiving_2025")
                  for m in ("lgb_tuned", "seasonal_naive")]).to_csv(res / "final_stress.csv", index=False)  # fmt: skip
    pd.DataFrame({"zone": [1, 2], "model": "lgb_tuned", "wape": [0.1, np.nan]}).to_csv(
        res / "final_zone.csv", index=False
    )
    (res.parent / "warehouse_run.json").write_text(
        json.dumps({"input_rows": 1234, "accepted_rows": 1230, "rejected_rows": 4}),
        encoding="utf-8",
    )
    _write_bands(s)
    path = build_site(s, _geo(), tmp_path / "site")
    page = path.read_text("utf-8")
    for label in ("Historical observation", "Evaluation of a past period", "Development experiment (2024 data only)",
                  "SIMULATED scenario"):  # fmt: skip
        assert label in page
    assert "have not been run for this build" in page and "has not been run for this build" in page
    assert "https://" not in page.split("<footer>")[0]  # no external resources are loaded
    script = (path.parent / "explorer.js").read_text("utf-8")
    assert "alert(1)</script>" not in page + script  # a hostile zone name cannot close a script
    assert '<script src="explorer.js">' in page
    assert "The 2026 test has not been run for this build" in page
    data = json.loads(script.removeprefix("window.EXPLORER=").rstrip(";\n"))
    assert data["zones"][0]["name"].startswith("</script>") or any(
        "</script>" in z["name"] for z in data["zones"]
    )
    assert data["windows"]
    assert {z["id"]: z["cov"] for z in data["zones"]} == {1: 25.0, 2: 100.0}
    one, two = data["series"]["1|2025-03-03"], data["series"]["2|2025-03-03"]
    assert (one["hit"], one["n"]) == (1, 4) and (two["hit"], two["n"]) == (3, 3)
    assert one["y"] == [5, 9, 9, 9] and two["y"][3] is None
    assert len(data["windows"][0]["t"]) == 4
    assert "all zones pooled (100% of zones fall outside 75" in page


def test_explorer_refuses_a_zone_with_missing_hours(app_settings: Settings, tmp_path: Path) -> None:
    from metropulse.site import _explorer_data

    s = app_settings.model_copy(update={"paths": app_settings.paths.model_copy(
        update={"reports_dir": tmp_path / "reports", "data_dir": tmp_path / "data"})})  # fmt: skip
    _write_bands(s)
    path = s.paths.data_dir / "gold" / "extended" / "phase4" / "bands_1h.parquet"
    pd.read_parquet(path).iloc[:-1].to_parquet(path)
    cover = pd.DataFrame(
        {"zone": [1, 2], "mean_trips": [9.0, 1.0], "cov_80_1h": [0.25, 1.0]}
    ).set_index("zone")
    with pytest.raises(ValueError, match="zone 2 is missing hours"):
        _explorer_data(path, cover, _geo())


def test_noise_floor_sentence_reports_the_computed_share() -> None:
    from metropulse.site import noise_floor_sentence

    text = noise_floor_sentence(0.5, 2.0)
    assert "0.50" in text and "2.00" in text and "25%" in text and "Poisson" in text
    assert "irreducible" not in text  # the share is reported, not asserted as a conclusion


def test_fleet_section_orders_windows_by_date_and_shows_paired_cells(tmp_path: Path) -> None:
    from metropulse.site import _fleet_html

    rows = []
    for g, v in (
        ("window", "late"),
        ("window", "early"),
        ("all windows", "all"),
        ("day type", "holiday"),
    ):
        for p, d in (
            ("point_forecast_opt", 0.0),
            ("static_historical", 0.012),
            ("uncertainty_aware_opt", -0.001),
        ):
            rows.append({"group": g, "value": v, "metric": "unmet_rate", "policy": p, "mean": 0.25 + d,
                         "diff_vs_point_forecast_opt": d, "diff_ci_low": d - 0.002, "diff_ci_high": d + 0.002, "days": 7})  # fmt: skip
    pd.DataFrame(rows).to_csv(tmp_path / "policy_intervals.csv", index=False)
    windows = [
        {"window": "early", "days": ["2024-10-07"]},
        {"window": "late", "days": ["2025-07-07"]},
    ]
    (tmp_path / "run.json").write_text(json.dumps({"windows": windows}), encoding="utf-8")
    page = _fleet_html(tmp_path)
    assert page.index(">early<") < page.index(
        ">late<"
    )  # chronological, not alphabetical by file order
    assert "+1.20 [+1.00, +1.40]" in page and "SIMULATED" in page and "Day type: holiday" in page
    assert "fewer trips unserved than a static allocation in 2 of 2 windows" in page
