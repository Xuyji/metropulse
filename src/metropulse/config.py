"""Layered configuration: configs/base.yaml, then configs/profiles/<profile>.yaml on top.

The profile comes from the argument, else $METROPULSE_PROFILE, else "small".
The config directory comes from the argument, else $METROPULSE_CONFIG_DIR, else <repo>/configs.
"""

from __future__ import annotations

import calendar
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Profile = Literal["small", "pilot", "study", "extended"]
PROFILES: tuple[Profile, ...] = ("small", "pilot", "study", "extended")
Month = Annotated[str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]

# shortcut: assumes the src/ layout checkout; set METROPULSE_CONFIG_DIR when installed as a wheel.
_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    base_url: str
    zone_lookup_url: str
    dataset: Literal["fhvhv"]
    start_month: Month
    end_month: Month
    sample_fraction: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> DataConfig:
        if self.start_month > self.end_month:  # "YYYY-MM" strings sort chronologically
            raise ValueError(f"start_month {self.start_month} is after end_month {self.end_month}")
        return self

    @property
    def first_day(self) -> date:
        return date(int(self.start_month[:4]), int(self.start_month[5:]), 1)

    @property
    def last_day(self) -> date:
        y, m = int(self.end_month[:4]), int(self.end_month[5:])
        return date(y, m, calendar.monthrange(y, m)[1])


class ComputeConfig(_Strict):
    threads: int = Field(ge=1)
    memory_limit: str = Field(pattern=r"^\d+(MB|GB)$")
    # DuckDB: False lets large CREATE/COPY stream without keeping row order (ADR-0019 E1). The
    # panel is still written in (zone, hour) order by an explicit sorted COPY, checked on write.
    preserve_insertion_order: bool = True


class PathsConfig(_Strict):
    data_dir: Path
    reports_dir: Path


class ModelConfig(_Strict):
    """Chronological splits by *target* date (local NY): train <= train_end < calib <= calib_end < test."""

    quantiles: tuple[float, float, float]
    horizons: tuple[int, ...] = Field(min_length=1)
    train_end: date
    calib_end: date
    wait_sample_fraction: float = Field(gt=0, le=1)
    boosting_rounds: int = Field(ge=10)

    @model_validator(mode="after")
    def _valid(self) -> ModelConfig:
        lo, mid, hi = self.quantiles
        if not 0 < lo < mid < hi < 1:
            raise ValueError(
                f"quantiles must satisfy 0 < lower < median < upper < 1: {self.quantiles}"
            )
        if any(h < 1 for h in self.horizons):
            raise ValueError("horizons are whole hours >= 1")
        if self.train_end >= self.calib_end:
            raise ValueError("train_end must be before calib_end")
        return self


class StressPeriod(_Strict):
    name: str
    start: date
    end: date


class MonitoringConfig(_Strict):
    """Alert thresholds. Rationale for each value: docs/monitoring.md."""

    coverage_tolerance: float = Field(gt=0, lt=1)
    psi_warn: float = Field(gt=0)
    psi_alert: float = Field(gt=0)
    missing_rate_alert: float = Field(ge=0, le=1)
    pinball_degradation_alert: float = Field(gt=0)
    consecutive_windows_for_retrain: int = Field(ge=1)
    anomaly_width_multiple: float = Field(gt=0)


class ResearchConfig(_Strict):
    """Forecasting study design (docs/research_report.md). Development data ends at dev_end;
    everything after it up to final_end is the untouched final test, used once."""

    horizons: tuple[int, ...] = Field(min_length=1)
    dev_end: date
    final_end: date
    train_window_days: int = Field(ge=28)
    validation_days: int = Field(ge=1)  # inner early-stopping window at the end of training
    fold_test_days: int = Field(ge=1)
    tuning_origins: tuple[date, ...] = Field(min_length=1)
    selection_origins: tuple[date, ...] = Field(min_length=1)
    ablation_origins: tuple[date, ...] = Field(min_length=1)
    refit_origins: tuple[date, ...] = ()
    tuning_trials: int = Field(ge=1)
    max_boosting_rounds: int = Field(ge=10)
    bootstrap_reps: int = Field(ge=100)
    bootstrap_block_days: int = Field(ge=1)
    shap_sample: int = Field(ge=100)

    @model_validator(mode="after")
    def _no_final_test_leak(self) -> ResearchConfig:
        dev_origins = (*self.tuning_origins, *self.selection_origins, *self.ablation_origins)
        last_dev_day = max(dev_origins) + timedelta(days=self.fold_test_days - 1)
        if last_dev_day > self.dev_end:
            raise ValueError("a development fold reaches past dev_end into the final test")
        if set(self.tuning_origins) & set(self.selection_origins):
            raise ValueError("tuning and model-selection folds must be disjoint")
        if any(o <= self.dev_end or o > self.final_end for o in self.refit_origins):
            raise ValueError("refit origins must lie inside the final test period")
        if self.dev_end >= self.final_end:
            raise ValueError("dev_end must be before final_end")
        return self


class FleetWindow(_Strict):
    """One evaluation window of the multi-window fleet study (season, holiday, regime)."""

    name: str = Field(min_length=1)
    start: date
    days: int = Field(ge=1, le=28)


class OptimizationConfig(_Strict):
    """Hypothetical fleet simulator (docs/optimization.md). Every supply and cost value here is an
    assumption, not an observation: the public data has no driver supply. Costs are abstract units."""

    od_months: tuple[Month, ...] = Field(min_length=1)  # trips used for OD flows and travel times
    eval_start: date
    eval_days: int = Field(ge=1)
    sensitivity_days: int = Field(ge=1)
    calibration_weeks: int = Field(ge=1)  # forecast-error history for uncertainty scenarios
    scenarios: int = Field(ge=1)
    fleet_multiplier: float = Field(gt=0)  # x vehicles needed to serve the mean hour at capacity
    fleet_multiplier_grid: tuple[float, ...] = Field(min_length=1)
    reposition_cost_per_minute: float = Field(ge=0)
    reposition_cost_grid: tuple[float, ...] = Field(min_length=1)
    unmet_penalty: float = Field(gt=0)  # cost units per unserved trip
    max_reposition_minutes: float = Field(gt=0, le=60)
    min_pair_trips: int = Field(ge=1)  # pairs observed less often get no repositioning arc
    min_service_ratio: float = Field(ge=0, le=1)
    min_service_grid: tuple[float, ...] = Field(min_length=1)
    low_volume_threshold: float = Field(gt=0)  # zones under this mean trips/h get min service
    zone_capacity_multiple: float = Field(gt=0)
    demand_shock_grid: tuple[float, ...] = Field(min_length=1)
    min_service_penalty: float = Field(gt=0)  # per trip-equivalent of min-service shortfall
    # Multi-window study (`metropulse fleet --windows`): same policies over several seasons.
    windows: tuple[FleetWindow, ...] = ()
    window_sensitivity: tuple[str, ...] = ()  # windows that also get the sensitivity grid
    window_sensitivity_days: int = Field(7, ge=1)

    @model_validator(mode="after")
    def _od_before_eval(self) -> OptimizationConfig:
        last = max(self.od_months)
        if date(int(last[:4]), int(last[5:]), 1) >= self.eval_start.replace(day=1):
            raise ValueError("od_months must end before the evaluation month (no hindsight)")
        for w in self.windows:
            if date(int(last[:4]), int(last[5:]), 1) >= w.start.replace(day=1):
                raise ValueError(f"window {w.name!r} starts before od_months end (no hindsight)")
        names = [w.name for w in self.windows]
        if len(set(names)) != len(names) or not set(self.window_sensitivity) <= set(names):
            raise ValueError("window names must be unique and window_sensitivity must name windows")
        if self.min_service_penalty <= self.unmet_penalty:
            raise ValueError("min_service_penalty must exceed unmet_penalty to act as a constraint")
        return self


class Settings(_Strict):
    profile: Profile
    seed: int
    data: DataConfig
    compute: ComputeConfig
    paths: PathsConfig
    model: ModelConfig
    monitoring: MonitoringConfig
    stress_periods: tuple[StressPeriod, ...] = ()
    research: ResearchConfig | None = None
    optimization: OptimizationConfig | None = None

    @model_validator(mode="after")
    def _splits_inside_data(self) -> Settings:
        if (
            not self.data.first_day
            <= self.model.train_end
            < self.model.calib_end
            < self.data.last_day
        ):
            raise ValueError(
                "train_end and calib_end must fall inside the data months, leaving a test period"
            )
        r = self.research
        if r is not None:
            if r.final_end > self.data.last_day:
                raise ValueError("research.final_end is after the last data day")
            earliest = min((*r.tuning_origins, *r.selection_origins, *r.ablation_origins))
            if earliest - timedelta(days=r.train_window_days + 28) < self.data.first_day:
                raise ValueError(
                    "first fold's training window (plus 4-week lag warm-up) precedes the data"
                )
        return self


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return loaded


def load_settings(profile: str | None = None, config_dir: Path | None = None) -> Settings:
    name = profile or os.environ.get("METROPULSE_PROFILE", "small")
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; expected one of {PROFILES}")
    cfg_dir = config_dir or Path(os.environ.get("METROPULSE_CONFIG_DIR", _DEFAULT_CONFIG_DIR))
    merged = _deep_merge(
        _read_yaml(cfg_dir / "base.yaml"), _read_yaml(cfg_dir / "profiles" / f"{name}.yaml")
    )
    return Settings.model_validate({**merged, "profile": name})
