"""API integration tests over a complete synthetic artifact set (tests/app_fixtures.py)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from metropulse.api.main import app

PROVENANCE = {"historical", "forecast", "evaluation", "simulated", "reference"}


@pytest.fixture
def client(api_store: Any) -> TestClient:
    return TestClient(app)


@pytest.mark.parametrize(
    ("path", "provenance"),
    [
        ("/zones", "reference"),
        ("/zones/stats?year=2023", "historical"),
        ("/zones/stats?year=2023&hour_of_day=8", "historical"),
        ("/zones/1/history?start=2023-03-01&end=2023-03-03", "historical"),
        ("/volume/monthly", "historical"),
        ("/waits/1", "historical"),
        ("/od/flows?origin=1&top=3", "historical"),
        ("/forecasts?zone_id=1&horizon=1&start=2023-06-05&end=2023-06-06", "forecast"),
        ("/forecasts/snapshot?target_time=2023-06-05T08:00&horizon=6", "forecast"),
        ("/forecasts/range", "forecast"),
        ("/metrics/tables/final_horizon", "evaluation"),
        ("/metrics/tables/fleet_intervals", "simulated"),
        ("/metrics/intervals", "evaluation"),
        ("/model-health", "evaluation"),
        ("/phases", "evaluation"),
        ("/reproducibility", "evaluation"),
    ],
)
def test_every_endpoint_declares_its_provenance(
    client: TestClient, path: str, provenance: str
) -> None:
    r = client.get(path)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["provenance"] == provenance and body["provenance"] in PROVENANCE
    assert all("<profile>" not in s for s in body.get("sources", []))


def test_health_and_provenance_manifest(client: TestClient) -> None:
    h = client.get("/health").json()
    assert h["status"] == "ok" and all(h["artifacts"].values())
    manifest = client.get("/provenance").json()["manifest"]
    assert set(manifest["artifacts"]) >= {"forecasts.parquet", "zones.geojson"}
    assert all(len(v) == 64 for v in manifest["sources_sha256"].values())  # SHA-256 of every input


def test_geojson_is_reprojected_to_nyc_lon_lat(client: TestClient) -> None:
    gj = client.get("/zones/geojson").json()
    assert len(gj["features"]) == 6
    lon, lat = gj["features"][0]["geometry"]["coordinates"][0][0][0]
    assert -74.3 < lon < -73.6 and 40.4 < lat < 41.0  # State Plane feet -> WGS84, inside NYC


def test_forecasts_carry_actuals_band_and_measured_coverage(client: TestClient) -> None:
    body = client.get("/forecasts?zone_id=2&horizon=24&start=2023-06-05&end=2023-06-07").json()
    assert body["interval_nominal"] == pytest.approx(0.8)
    assert "observed coverage" in body["note"]
    for p in body["points"]:
        assert p["lower"] <= p["upper"] and p["lower"] >= 0
        assert set(p["predictions"]) >= {"lgb_tuned", "seasonal_naive"}
    cal = client.get("/metrics/intervals").json()
    assert 0 <= cal["observed_coverage_final"] <= 1 and "development" in cal["method"]


def test_missing_hours_are_null_not_zero(client: TestClient) -> None:
    body = client.get("/zones/1/history?start=2023-03-12&end=2023-03-13").json()
    gap = [p for p in body["points"] if p["time"].startswith("2023-03-12T02")]
    assert gap and gap[0]["value"] is None


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/metrics/tables/../../etc/passwd", 404),
        ("/metrics/tables/not_a_table", 404),
        ("/forecasts?zone_id=1&horizon=1&start=2023-06-01&end=2023-08-01", 422),  # > 31 days
        ("/forecasts?zone_id=1&horizon=1&start=2023-06-05&end=2023-06-01", 422),  # reversed
        (
            "/forecasts?zone_id=1&horizon=1&start=2022-01-01&end=2022-01-02",
            404,
        ),  # outside test period
        ("/forecasts/snapshot?target_time=2023-06-05T08:00&horizon=1&model=gpt", 422),
        ("/zones/999/history?start=2023-03-01&end=2023-03-02", 422),
        # an offset (Z) used to crash against the zone-less New York times
        ("/zones/1/history?start=2023-03-01T00:00:00Z&end=2023-03-02T00:00:00Z", 422),
        ("/forecasts?zone_id=1&start=2023-06-01T00:00:00Z&end=2023-06-02T00:00:00Z", 422),
        ("/forecasts/snapshot?target_time=2023-06-05T08:00:00Z", 422),
    ],
)
def test_invalid_requests_fail_cleanly(client: TestClient, path: str, status: int) -> None:
    r = client.get(path)
    assert r.status_code == status, r.text
    assert "detail" in r.json()


def test_missing_artifact_is_a_503_with_build_instructions(
    client: TestClient, api_store: Any
) -> None:
    from metropulse.api.service import Store

    empty = Store(
        api_store.settings.model_copy(update={"profile": "pilot"})
    )  # no serving for this profile
    import metropulse.api.main as main

    main.store = lambda: empty  # type: ignore[assignment]  # monkeypatch fixture restores it
    r = client.get("/volume/monthly")
    assert r.status_code == 503 and "serving" in r.json()["detail"]
    assert str(empty.serving) not in r.json()["detail"]  # no absolute path (it holds a username)


def test_scenario_is_simulated_conserves_fleet_and_validates(client: TestClient) -> None:
    body = {
        "day": "2023-06-05",
        "policies": ["static_historical", "point_forecast_opt"],
        "hour_of_day": 8,
    }
    r = client.post("/optimization/scenarios", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["provenance"] == "simulated" and "Hypothetical" in out["note"]
    for res in out["results"]:
        assert sum(res["staged_vehicles"].values()) == pytest.approx(out["fleet_size"], rel=1e-6)
        assert 0 <= res["metrics"]["unmet_rate"] <= 1
    bad = client.post("/optimization/scenarios", json={**body, "day": "2020-01-01"})
    assert bad.status_code == 422
    assert (
        client.post("/optimization/scenarios", json={**body, "fleet_multiplier": 99}).status_code
        == 422
    )
    assert (
        client.post("/optimization/scenarios", json={**body, "policies": ["magic"]}).status_code
        == 422
    )


def test_openapi_documents_every_route(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/forecasts", "/model-health", "/optimization/scenarios", "/zones/stats"} <= set(
        spec["paths"]
    )
    assert "simulated" in spec["info"]["description"].lower()


def test_exported_openapi_matches_the_code() -> None:
    import json
    from pathlib import Path

    exported = json.loads((Path(__file__).parents[1] / "docs" / "openapi.json").read_text("utf-8"))
    assert exported == app.openapi(), "docs/openapi.json is stale: run `make openapi`"


def test_scenario_policies_must_be_distinct_and_few(client: TestClient) -> None:
    base = {"day": "2023-06-05", "hour_of_day": 8}
    dup = client.post(
        "/optimization/scenarios", json={**base, "policies": ["point_forecast_opt"] * 2}
    )
    assert dup.status_code == 422 and "distinct" in dup.text
    many = [
        "static_historical",
        "proportional",
        "point_forecast_opt",
        "uncertainty_aware_opt",
        "oracle_hindsight",
    ]
    assert (
        client.post(
            "/optimization/scenarios", json={**base, "policies": [*many, "proportional"]}
        ).status_code
        == 422
    )


def test_each_request_is_logged_as_json_without_query_string(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    client.get("/health", params={"secret": "x"})
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    entry = next(e for e in lines if e["event"] == "api.request")
    assert entry["path"] == "/health" and entry["status"] == 200 and entry["ms"] >= 0
    assert "secret" not in json.dumps(entry)


def test_unhandled_error_is_logged_as_500(
    api_store: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    @app.get("/__test_boom", include_in_schema=False)
    def boom() -> None:
        raise RuntimeError("boom")

    try:
        r = TestClient(app, raise_server_exceptions=False).get("/__test_boom")
    finally:
        app.router.routes[:] = [
            rt for rt in app.router.routes if getattr(rt, "path", "") != "/__test_boom"
        ]
    assert r.status_code == 500
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    entry = next(e for e in lines if e["event"] == "api.request")
    assert entry["status"] == 500 and entry["level"] == "ERROR" and entry["path"] == "/__test_boom"
