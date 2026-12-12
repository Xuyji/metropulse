"""Every app page renders headless (Streamlit AppTest) against the fixture artifacts, in embedded mode."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

VIEWS = Path(__file__).parents[1] / "app" / "views"
PAGES = {
    "overview.py": ["Historical observation", "Evaluation metric"],
    "geospatial.py": ["Historical observation"],
    "forecasting.py": ["Evaluation metric"],
    "optimizer.py": ["SIMULATED", "Simulated scenarios"],
    "observability.py": ["Evaluation metric"],
    "policy.py": [],  # Phase 3 not built in the fixture: the page says how to build it
    "reproducibility.py": ["Evaluation metric"],
    "methodology.py": [],
}


@pytest.fixture(autouse=True)
def _embedded(api_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("METROPULSE_API_URL", raising=False)
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.mark.parametrize("page", list(PAGES))
def test_page_renders_without_errors_and_shows_provenance(page: str) -> None:
    at = AppTest.from_file(str(VIEWS / page), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    html = " ".join(m.value for m in at.markdown)
    for label in PAGES[page]:
        assert label in html, f"{page}: missing provenance label {label!r}"


def test_optimizer_runs_a_scenario_end_to_end() -> None:
    at = AppTest.from_file(str(VIEWS / "optimizer.py"), default_timeout=180).run()
    at.date_input[0].set_value(date(2023, 6, 5))
    at.number_input[0].set_value(8)
    at.multiselect[0].set_value(["static_historical", "point_forecast_opt"])
    at.button[0].click().run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    assert "scenario_result" in at.session_state
    res = at.session_state["scenario_result"]
    assert res["provenance"] == "simulated" and len(res["results"]) == 2


def test_missing_artifacts_show_a_warning_not_a_crash(
    api_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import metropulse.api.main as main
    from metropulse.api.service import Store

    empty = Store(api_store.settings.model_copy(update={"profile": "pilot"}))
    monkeypatch.setattr(main, "store", lambda: empty)
    at = AppTest.from_file(str(VIEWS / "overview.py"), default_timeout=60).run()
    assert not at.exception
    assert any("unavailable" in w.value for w in at.warning)


@pytest.mark.parametrize("page", list(PAGES))
def test_heading_levels_are_not_skipped(page: str) -> None:
    at = AppTest.from_file(str(VIEWS / page), default_timeout=120).run()
    assert len(at.title) == 1  # exactly one h1 per page
    if len(at.subheader):
        assert len(at.header), f"{page}: h3 without any h2"


def test_every_map_has_a_table_view_for_screen_readers() -> None:
    at = AppTest.from_file(str(VIEWS / "overview.py"), default_timeout=120).run()
    labels = [e.label for e in at.expander]
    assert any("table view" in lab for lab in labels), labels


def test_methodology_docs_never_add_a_second_h1() -> None:
    from metropulse.ui.theme import demote

    out = demote("# Title\n## Section\ntext # not a heading\n")
    assert out.splitlines()[:2] == ["## Title", "### Section"] and "text # not a heading" in out


def test_side_by_side_maps_share_one_colour_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    import metropulse.ui.maps as maps

    calls: list[tuple[str, Any]] = []
    original = maps.choropleth

    def spy(geojson: Any, values: Any, label: str, *args: Any, **kwargs: Any) -> None:
        calls.append((label, kwargs.get("edges")))
        original(geojson, values, label, *args, **kwargs)

    monkeypatch.setattr(maps, "choropleth", spy)
    at = AppTest.from_file(str(VIEWS / "geospatial.py"), default_timeout=120).run()
    assert not at.exception
    pred = [e for lab, e in calls if lab == "Predicted trips"]
    act = [e for lab, e in calls if lab == "Actual trips"]
    assert pred and act and pred[0] is not None and pred[0] == act[0]


def test_phase_sections_render_from_the_committed_results(
    api_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 10 audit: the dashboard's Phase 1-3 sections against the real committed results
    (reports/generated/actual/extended), not a fixture."""
    import json

    reports = Path(__file__).parents[1] / "reports" / "generated"
    monkeypatch.setattr(api_store, "reports", reports)
    monkeypatch.setattr(api_store, "monitoring_profile", "extended")
    p1 = json.loads(
        (reports / "actual" / "extended" / "phase1" / "select_summary.json").read_text("utf-8")
    )
    at = AppTest.from_file(str(VIEWS / "forecasting.py"), default_timeout=180).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    text = " ".join(m.value for m in at.markdown)
    assert f"Adopted model: `{p1['winner']}`" in text and "Adopted groups:" in text
    at = AppTest.from_file(str(VIEWS / "policy.py"), default_timeout=180).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    assert any("difference-in-differences association" in h.value for h in at.header)
