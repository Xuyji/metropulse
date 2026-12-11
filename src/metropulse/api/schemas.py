"""Typed API contracts. Every response states where its numbers come from."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Provenance = Literal["historical", "forecast", "evaluation", "simulated", "reference"]
PROVENANCE_HELP = {
    "historical": "Observed completed trips from public TLC records (historical replay, not live).",
    "forecast": "Model predictions for past periods, shown next to what actually happened.",
    "evaluation": "Error and calibration metrics computed on held-out data.",
    "simulated": "Hypothetical fleet scenarios under stated assumptions. Not observed outcomes.",
    "reference": "Static reference data (zone geometry and names).",
}


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provenance: Provenance
    sources: list[str] = Field(description="Artifacts the numbers were read from")
    note: str | None = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    profile: str
    artifacts: dict[str, bool]
    serving_generated_at: str | None


class Zone(BaseModel):
    zone_id: int
    zone: str
    borough: str
    service_zone: str


class ZonesResponse(Envelope):
    zones: list[Zone]


class ZoneStat(BaseModel):
    zone_id: int
    mean_trips_per_hour: float
    zero_hour_share: float | None = None
    median_wait_seconds: float | None = None


class ZoneStatsResponse(Envelope):
    year: int
    hour_of_day: int | None
    stats: list[ZoneStat]


class SeriesPoint(BaseModel):
    time: datetime
    value: float | None


class HistoryResponse(Envelope):
    zone_id: int
    points: list[SeriesPoint]


class MonthlyVolume(BaseModel):
    month: str
    borough: str
    trips: int


class MonthlyVolumeResponse(Envelope):
    rows: list[MonthlyVolume]


class WaitResponse(Envelope):
    zone_id: int
    histogram_minutes: list[int] = Field(description="Trip counts per 1-minute bin, 0..59")
    quantiles_seconds: dict[str, float]
    sample_trips: int


class Flow(BaseModel):
    origin: int
    destination: int
    trips: int
    median_minutes: float


class FlowsResponse(Envelope):
    flows: list[Flow]


class ForecastPoint(BaseModel):
    target_time: datetime
    actual: float
    predictions: dict[str, float]
    lower: float
    upper: float


class ForecastResponse(Envelope):
    zone_id: int
    horizon: int
    interval_nominal: float
    points: list[ForecastPoint]


class SnapshotRow(BaseModel):
    zone_id: int
    actual: float
    predicted: float
    lower: float
    upper: float


class SnapshotResponse(Envelope):
    target_time: datetime
    horizon: int
    model: str
    rows: list[SnapshotRow]


class TableResponse(Envelope):
    columns: list[str]
    rows: list[dict[str, Any]]


PolicyName = Literal["static_historical", "proportional", "point_forecast_opt", "uncertainty_aware_opt",
                     "oracle_hindsight"]  # fmt: skip


def _default_policies() -> list[PolicyName]:
    return ["static_historical", "point_forecast_opt"]


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: date | None = Field(None, description="Simulated day; default = first evaluation day")
    fleet_multiplier: float = Field(1.0, ge=0.25, le=3.0)
    demand_shock: float = Field(1.0, ge=0.5, le=2.0)
    reposition_cost_per_minute: float = Field(0.5, ge=0.0, le=10.0)
    min_service_ratio: float = Field(0.5, ge=0.0, le=1.0)
    policies: list[PolicyName] = Field(default_factory=_default_policies, min_length=1, max_length=5,
                                       description="Distinct policies; each costs one simulated day of LPs")  # fmt: skip
    hour_of_day: int = Field(
        18, ge=0, le=23, description="Hour whose allocation is returned per zone"
    )

    @field_validator("policies")
    @classmethod
    def _unique(cls, v: list[PolicyName]) -> list[PolicyName]:
        if len(set(v)) != len(v):  # bounds the work one request can trigger
            raise ValueError("policies must be distinct")
        return v


class PolicyResult(BaseModel):
    policy: str
    metrics: dict[str, float]
    staged_vehicles: dict[int, float] = Field(description="Vehicles per zone at hour_of_day")
    served_trips: dict[int, float]


class ScenarioResponse(Envelope):
    request: ScenarioRequest
    fleet_size: float
    demand_trips: float
    results: list[PolicyResult]
    runtime_seconds: float


class MonitoringResponse(Envelope):
    """Phase 6 monitoring replay: thresholds set on 2024 variability (ADR-0018)."""

    summary: dict[str, Any]
    timeline: list[dict[str, Any]]
    feature_drift: list[dict[str, Any]]
    concept_daily: list[dict[str, Any]]
    coverage: list[dict[str, Any]]
    completeness: list[dict[str, Any]]
    validity: list[dict[str, Any]]
    slices: list[dict[str, Any]]
    anomalies: list[dict[str, Any]]
    schema_months: list[dict[str, Any]]
    skew: list[dict[str, Any]]
    methods: list[dict[str, Any]]
    gates: list[dict[str, Any]]
    registry_events: list[dict[str, Any]]
    lifecycle: dict[str, Any]


class ModelHealthResponse(Envelope):
    model_versions: list[dict[str, Any]]
    weekly: list[dict[str, Any]]
    drift: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    retrain_triggers: list[dict[str, Any]]
    anomalies: list[dict[str, Any]]
    data_quality: list[dict[str, Any]]
    experiments: list[dict[str, Any]]
