"""MetroPulse API. Interactive docs at /docs (OpenAPI at /openapi.json).

Read-only over computed artifacts, plus one compute endpoint (POST /optimization/scenarios) that
runs the hypothetical fleet simulator. Every response carries `provenance` and `sources`.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from pydantic import NaiveDatetime  # data is New York wall-clock time: an offset is a 422

from metropulse import __version__
from metropulse.api.schemas import (
    PROVENANCE_HELP,
    Flow,
    FlowsResponse,
    ForecastPoint,
    ForecastResponse,
    Health,
    HistoryResponse,
    ModelHealthResponse,
    MonitoringResponse,
    MonthlyVolume,
    MonthlyVolumeResponse,
    PolicyResult,
    ScenarioRequest,
    ScenarioResponse,
    SeriesPoint,
    SnapshotResponse,
    SnapshotRow,
    TableResponse,
    WaitResponse,
    Zone,
    ZonesResponse,
    ZoneStat,
    ZoneStatsResponse,
)
from metropulse.api.service import TABLES, ArtifactMissing, Store
from metropulse.ops import log

MAX_RANGE = timedelta(days=31)
MODELS = ["seasonal_naive", "hist_median_4wk", "negbin_glm", "lgb_tuned", "lgb_tuned_refit"]

app = FastAPI(
    title="MetroPulse API",
    version=__version__,
    description="Historical replay of public NYC TLC HVFHV data, forecast evaluation, and "
    "SIMULATED fleet scenarios. Not a live feed; not production. Provenance classes: "
    + "; ".join(f"**{k}**: {v}" for k, v in PROVENANCE_HELP.items()),
)


@lru_cache(maxsize=1)
def store() -> Store:
    return Store()


@app.exception_handler(ArtifactMissing)
async def _missing(_: Request, exc: ArtifactMissing) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "kind": "artifact_missing"})


@app.exception_handler(ValueError)
async def _bad_value(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc), "kind": "invalid_request"})


@app.middleware("http")
async def _access_log(request: Request, call_next: Callable[[Request], Awaitable[Any]]) -> Any:
    started = time.perf_counter()
    status = 500  # an unhandled error escapes call_next; it is logged as the 500 it becomes
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        # the query string is left out: it carries user input
        log("api.request", level=logging.ERROR if status >= 500 else logging.INFO,
            method=request.method, path=request.url.path, status=status,
            ms=round(1000 * (time.perf_counter() - started), 2))  # fmt: skip


def _p(path: str) -> str:
    """Source path with the active profile filled in."""
    return path.replace("<profile>", store().settings.profile)


def _num(v: Any) -> float:
    f = float(v)
    return f if math.isfinite(f) else float("nan")


def _check_range(start: datetime, end: datetime) -> None:
    if end <= start:
        raise ValueError("end must be after start")
    if end - start > MAX_RANGE:
        raise ValueError(f"range is limited to {MAX_RANGE.days} days per request")


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> Health:
    s = store()
    avail = s.availability()
    gen = s.manifest.get("generated_at") if avail["serving"] else None
    return Health(status="ok" if all(avail.values()) else "degraded", profile=s.settings.profile,
                  artifacts=avail, serving_generated_at=gen)  # fmt: skip


@app.get("/provenance", tags=["meta"])
def provenance() -> dict[str, Any]:
    """Serving manifest: every artifact, its provenance class, and SHA-256 of its inputs."""
    return {"classes": PROVENANCE_HELP, "manifest": store().manifest}


@app.get("/zones", response_model=ZonesResponse, tags=["zones"])
def zones() -> ZonesResponse:
    z = store().zones
    return ZonesResponse(provenance="reference", sources=[_p("data/gold/<profile>/zones.parquet")], zones=[
        Zone(zone_id=int(r["zone_id"]), zone=str(r["zone"]), borough=str(r["borough"]),
             service_zone=str(r["service_zone"])) for r in z.to_dict("records")])  # fmt: skip


@app.get("/zones/geojson", tags=["zones"])
def zones_geojson() -> dict[str, Any]:
    """TLC taxi-zone polygons in WGS84 (reference)."""
    return store().geojson


@app.get("/zones/stats", response_model=ZoneStatsResponse, tags=["zones"])
def zone_stats(year: int = Query(2024, ge=2023, le=2025),
               hour_of_day: int | None = Query(None, ge=0, le=23)) -> ZoneStatsResponse:  # fmt: skip
    df = store().zone_stats(year, hour_of_day)
    if df.empty:
        raise HTTPException(404, f"no statistics for year {year}")
    stats = [ZoneStat(zone_id=int(r["zone"]), mean_trips_per_hour=_num(r["mean_trips"]),
                      zero_hour_share=None if not np.isfinite(r["zero_share"]) else float(r["zero_share"]),
                      median_wait_seconds=None if not np.isfinite(r["median_wait"]) else float(r["median_wait"]))
             for r in df.to_dict("records")]  # fmt: skip
    return ZoneStatsResponse(provenance="historical", sources=[_p("data/serving/<profile>/zone_stats.parquet"),
                             "zone_hour_profile.parquet"], year=year, hour_of_day=hour_of_day, stats=stats)  # fmt: skip


@app.get("/zones/{zone_id}/history", response_model=HistoryResponse, tags=["zones"])
def zone_history(zone_id: int = Path(ge=1, le=265), start: NaiveDatetime = Query(...),
                 end: NaiveDatetime = Query(...)) -> HistoryResponse:  # fmt: skip
    _check_range(start, end)
    df = store().history(zone_id, start, end)
    pts = [
        SeriesPoint(time=t, value=None if v != v else float(v))
        for t, v in zip(df["hour"], df["trips"], strict=True)
    ]
    return HistoryResponse(provenance="historical", sources=[_p("data/gold/<profile>/panel.parquet")],
                           note="Missing and DST-overlap hours are null, not zero.", zone_id=zone_id, points=pts)  # fmt: skip


@app.get("/volume/monthly", response_model=MonthlyVolumeResponse, tags=["zones"])
def monthly_volume() -> MonthlyVolumeResponse:
    df = store().serving_table("monthly_volume.parquet")
    return MonthlyVolumeResponse(provenance="historical", sources=[_p("data/serving/<profile>/monthly_volume.parquet")],
                                 rows=[MonthlyVolume(month=r["month"], borough=r["borough"], trips=int(r["trips"]))
                                       for r in df.to_dict("records")])  # fmt: skip


@app.get("/waits/{zone_id}", response_model=WaitResponse, tags=["zones"])
def waits(zone_id: int = Path(ge=1, le=265)) -> WaitResponse:
    hist, quant, n = store().waits(zone_id)
    return WaitResponse(provenance="historical", sources=[_p("data/serving/<profile>/wait_histogram.parquet")],
                        note="Completed trips only: riders who gave up are absent, so waits are biased low.",
                        zone_id=zone_id, histogram_minutes=hist, quantiles_seconds=quant, sample_trips=n)  # fmt: skip


@app.get("/od/flows", response_model=FlowsResponse, tags=["zones"])
def od_flows(
    origin: int | None = Query(None, ge=1, le=263), top: int = Query(50, ge=1, le=2000)
) -> FlowsResponse:
    df = store().flows(origin, top)
    opt = store().settings.optimization
    months = ", ".join(opt.od_months) if opt else "n/a"
    return FlowsResponse(provenance="historical", sources=[_p("data/gold/<profile>/od/od_pairs.parquet")],
                         note=f"Trips by pickup and dropoff zone, months {months}.",
                         flows=[Flow(origin=int(r["pu"]), destination=int(r["dest"]), trips=int(r["trips"]),
                                     median_minutes=float(r["median_minutes"])) for r in df.to_dict("records")])  # fmt: skip


@app.get("/forecasts", response_model=ForecastResponse, tags=["forecasts"])
def forecasts(zone_id: int = Query(ge=1, le=263), horizon: int = Query(1), start: NaiveDatetime = Query(...),
              end: NaiveDatetime = Query(...)) -> ForecastResponse:  # fmt: skip
    _check_range(start, end)
    df = store().forecasts(zone_id, horizon, start, end)
    if df.empty:
        raise HTTPException(
            404, "no forecasts for that zone, horizon and range (final test period only)"
        )
    cal = store().interval_calibration()
    pts = [ForecastPoint(target_time=r["target_time"], actual=float(r["target"]),
                         predictions={m: float(r[m]) for m in MODELS}, lower=float(r["lo"]), upper=float(r["hi"]))
           for r in df.to_dict("records")]  # fmt: skip
    return ForecastResponse(provenance="forecast", sources=[_p("data/serving/<profile>/forecasts.parquet")],
                            note=f"Band: {cal['method']}; observed coverage {cal['observed_coverage_final']:.3f}.",
                            zone_id=zone_id, horizon=horizon, interval_nominal=cal["nominal"], points=pts)  # fmt: skip


@app.get("/forecasts/snapshot", response_model=SnapshotResponse, tags=["forecasts"])
def forecast_snapshot(target_time: NaiveDatetime = Query(...), horizon: int = Query(1),
                      model: str = Query("lgb_tuned")) -> SnapshotResponse:  # fmt: skip
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    df = store().snapshot(target_time, horizon)
    if df.empty:
        raise HTTPException(404, "no forecasts at that hour (final test period only)")
    rows = [SnapshotRow(zone_id=int(r["zone"]), actual=float(r["target"]), predicted=float(r[model]),
                        lower=float(r["lo"]), upper=float(r["hi"])) for r in df.to_dict("records")]  # fmt: skip
    return SnapshotResponse(provenance="forecast", sources=[_p("data/serving/<profile>/forecasts.parquet")],
                            note="Band is for lgb_tuned.", target_time=target_time, horizon=horizon, model=model,
                            rows=rows)  # fmt: skip


@app.get("/forecasts/range", tags=["forecasts"])
def forecast_range() -> dict[str, Any]:
    lo, hi = store().forecast_range()
    return {
        "provenance": "forecast",
        "start": lo,
        "end": hi,
        "horizons": [1, 6, 24],
        "models": MODELS,
    }


@app.get("/metrics/tables/{name}", response_model=TableResponse, tags=["metrics"])
def metric_table(name: str) -> TableResponse:
    """Whitelisted result tables (see GET /metrics/tables)."""
    try:
        df, prov, src = store().table(name)
    except KeyError as e:
        raise HTTPException(404, f"unknown table {name!r}") from e
    rows = json.loads(
        df.replace([np.inf, -np.inf], np.nan).to_json(orient="records")
    )  # NaN -> null
    return TableResponse(provenance=prov, sources=[src], columns=list(df.columns), rows=rows)


@app.get("/metrics/tables", tags=["metrics"])
def metric_tables() -> dict[str, str]:
    return {k: v[1] for k, v in TABLES.items()}


@app.get("/metrics/intervals", tags=["metrics"])
def interval_metrics() -> dict[str, Any]:
    return {"provenance": "evaluation", "sources": [_p("data/serving/<profile>/interval_calibration.json")],
            **store().interval_calibration()}  # fmt: skip


@app.get("/model-health", response_model=ModelHealthResponse, tags=["health"])
def model_health() -> ModelHealthResponse:
    h = store().model_health()
    return ModelHealthResponse(provenance="evaluation", sources=h["sources"],
                               note="Monitoring replay of the reliability run; thresholds in docs/monitoring.md.",
                               model_versions=h["versions"], weekly=h["weekly"], drift=h["drift"], alerts=h["alerts"],
                               retrain_triggers=h["triggers"], anomalies=h["anomalies"],
                               data_quality=h["data_quality"], experiments=h["experiments"])  # fmt: skip


@app.get("/reproducibility", tags=["meta"])
def reproducibility() -> dict[str, Any]:
    """Reproduction checks, benchmark environment, artifact lineage and holdout status."""
    r = store().reproducibility()
    sources = [x["source"] for x in r["reproductions"]] + (
        [r["benchmark_source"]] if r["benchmark_source"] else []
    )
    return {"provenance": "evaluation", "sources": sources, **r}


@app.get("/phases", tags=["metrics"])
def phases() -> dict[str, Any]:
    """Decision summaries of Phases 1-5 (ADR-0013..0017), or what is missing and how to build it.
    Phase 5 results are SIMULATED; the others are evaluations of past periods."""
    p = store().phases()
    return {"provenance": "evaluation", "note": "Phase 5 summaries are simulated (ADR-0017).", **p}


@app.get("/monitoring", response_model=MonitoringResponse, tags=["health"])
def monitoring() -> MonitoringResponse:
    """Phase 6 monitoring replay of 2024-2025 (historical replay, not a live feed)."""
    m = store().monitoring()
    sources = m.pop("sources")
    m["schema_months"] = m.pop("schema")  # `schema` shadows a pydantic attribute
    return MonitoringResponse(provenance="evaluation", sources=sources,
                              note="Thresholds set on 2024 variability with a budget of one false alert per 26 weeks per family; see ADR-0018.",
                              **m)  # fmt: skip


@app.get("/optimization/bounds", tags=["optimization"])
def scenario_bounds() -> dict[str, Any]:
    """Days the simulator can replay (after the forecast-error calibration window)."""
    return {"provenance": "simulated", **store().scenario_bounds()}


@lru_cache(maxsize=32)
def _scenario_cached(req_json: str) -> dict[str, Any]:
    return store().scenario(ScenarioRequest.model_validate_json(req_json))


@app.post("/optimization/scenarios", response_model=ScenarioResponse, tags=["optimization"])
def run_scenario(req: ScenarioRequest) -> ScenarioResponse:
    """Run the SIMULATED fleet model for one day (about 4-20 s per policy). Cached by request."""
    out = _scenario_cached(req.model_dump_json())
    return ScenarioResponse(provenance="simulated", sources=[_p("data/gold/<profile>/panel.parquet"), _p("data/gold/<profile>/od/od_pairs.parquet")],
                            note="Hypothetical fleet; costs in abstract units; demand = historical completed trips.",
                            request=req.model_copy(update={"day": out["day"]}), fleet_size=out["fleet_size"],
                            demand_trips=out["demand_trips"], runtime_seconds=out["runtime_seconds"],
                            results=[PolicyResult(**r) for r in out["results"]])  # fmt: skip
