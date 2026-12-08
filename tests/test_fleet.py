"""Fleet optimization and simulator tests (synthetic inputs; outputs are SIMULATED by design)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from gold_io import write_gold
from metropulse.config import OptimizationConfig, Settings, load_settings
from metropulse.decision import Inputs, intervals, run_experiment, run_fleet_study
from metropulse.fleet import Arcs, HourInputs, Params, make_policies, simulate_day, solve_allocation
from metropulse.od import Network, make_network, od_dir
from test_research import synthetic_panel

Z = 263


def tiny_network(minutes: float = 10.0) -> Network:
    """Zones 1-3 connected both ways in `minutes`; every other zone isolated."""
    pairs = pd.DataFrame([(i, j, 100, minutes) for i in (1, 2, 3) for j in (1, 2, 3)],
                         columns=["pu", "dest", "trips", "median_minutes"])  # fmt: skip
    hourly = pd.DataFrame([(i, j, h, 10) for i in (1, 2, 3) for j in (1, 2, 3) for h in range(24)],
                          columns=["pu", "dest", "hod", "trips"])  # fmt: skip
    zones = pd.DataFrame({"LocationID": range(1, Z + 1), "Borough": "Queens"})
    return make_network(
        pairs, hourly, {"mean_trip_minutes": 19.0, "mean_wait_minutes": 5.0}, zones, 20
    )


def _params(fleet: float = 10.0, cost: float = 0.5) -> Params:
    return Params(
        fleet, cost, unmet_penalty=10.0, min_service_penalty=100.0, max_reposition_minutes=20
    )


def test_network_capacity_fallback_and_flows() -> None:
    net = tiny_network()
    assert net.trips_per_vehicle_hour == pytest.approx(60 / 24)
    assert net.observed[0, 1] and not net.observed[0, 5]
    assert net.travel_minutes[0, 5] == pytest.approx(10.0)  # borough-pair fallback, not observed
    np.testing.assert_allclose(net.flow.sum(axis=2), 1.0)
    assert net.flow[5, 7, 7] == 1.0  # origin with no trips: vehicles stay where they are


def test_lp_repositions_when_worth_it_and_not_when_too_costly() -> None:
    net = tiny_network(minutes=10)
    arcs = Arcs.build(net, 20)
    c = net.trips_per_vehicle_hour
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros(Z)
    demand[1] = 20  # zone 2 needs 20 / (c * 50/60) = 9.6 vehicles
    plan = solve_allocation(state, demand[None], arcs, c, _params(), np.full(Z, 1e9), np.zeros(Z))
    assert plan.diagnostics["status"] == "optimal"
    assert plan.capacity[1] == pytest.approx(20, rel=1e-6)
    assert plan.staged.sum() == pytest.approx(10)
    expensive = solve_allocation(
        state, demand[None], arcs, c, _params(cost=100), np.full(Z, 1e9), np.zeros(Z)
    )
    assert expensive.moves.sum() == pytest.approx(0, abs=1e-9)  # 1000 per vehicle > value of 20.8


def test_zone_capacity_caps_staging() -> None:
    net = tiny_network()
    arcs = Arcs.build(net, 20)
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros(Z)
    demand[1] = 100
    cap = np.full(Z, 1e9)
    cap[1] = 3
    plan = solve_allocation(
        state, demand[None], arcs, net.trips_per_vehicle_hour, _params(), cap, np.zeros(Z)
    )
    assert plan.staged[1] == pytest.approx(3)


def test_unreachable_min_service_shows_as_slack_and_violation() -> None:
    net = tiny_network()
    arcs = Arcs.build(net, 20)
    state = np.zeros(Z)
    state[0] = 10
    need = np.zeros(Z)
    need[100] = 5  # isolated zone: no arc can reach it
    plan = solve_allocation(
        state, np.zeros((1, Z)), arcs, net.trips_per_vehicle_hour, _params(), np.full(Z, 1e9), need
    )
    assert plan.diagnostics["min_service_slack"] == pytest.approx(5)
    low = np.zeros(Z, dtype=bool)
    low[100] = True
    f = np.zeros(Z)
    f[100] = 10
    hours = [HourInputs(h, f, f[None], f, state) for h in range(3)]
    pol = make_policies(arcs, net.trips_per_vehicle_hour, _params(), np.full(Z, 1e9), 0.5, low)
    res = simulate_day(pol["point_forecast_opt"], hours, state, net, arcs, _params(), 0.5, low)
    assert res["min_service_violations"] == 3  # one per hour


@pytest.mark.parametrize("name", ["static_historical", "proportional", "point_forecast_opt",
                                  "uncertainty_aware_opt", "oracle_hindsight"])  # fmt: skip
def test_every_policy_conserves_vehicles_and_never_overserves(name: str) -> None:
    net = tiny_network()
    arcs = Arcs.build(net, 20)
    rng = np.random.default_rng(0)
    state = np.zeros(Z)
    state[:3] = [6.0, 3.0, 1.0]
    hours = []
    for h in range(24):
        f = np.zeros(Z)
        f[:3] = rng.uniform(0, 15, 3)
        real = np.zeros(Z)
        real[:3] = rng.poisson(f[:3])
        hours.append(
            HourInputs(h, f, np.maximum(f[None] * rng.lognormal(0, 0.3, (5, Z)), 0), real, state)
        )
    pol = make_policies(
        arcs, net.trips_per_vehicle_hour, _params(), np.full(Z, 1e9), 0.0, np.zeros(Z, dtype=bool)
    )
    res = simulate_day(pol[name], hours, state, net, arcs, _params(), 0.0, np.zeros(Z, dtype=bool))
    assert res["end_state"].sum() == pytest.approx(10)  # simulate_day also asserts every hour
    assert (res["served"] <= res["demand"] + 1e-9).all()
    assert res["repositioning_cost"] >= 0


def test_config_rejects_hindsight_od_and_weak_min_service_penalty(fleet_settings: Settings) -> None:
    o = fleet_settings.optimization
    assert o is not None
    with pytest.raises(ValidationError, match="before the evaluation month"):
        OptimizationConfig.model_validate(o.model_dump() | {"od_months": ("2023-06",)})
    with pytest.raises(ValidationError, match="min_service_penalty"):
        OptimizationConfig.model_validate(o.model_dump() | {"min_service_penalty": 5.0})


def test_intervals_paired_difference_of_reference_is_zero() -> None:
    df = pd.DataFrame({"experiment": "e", "policy": ["a", "b"] * 5, "day": np.repeat(range(5), 2).astype(str),
                       "m": np.arange(10, dtype=float)})  # fmt: skip
    out = intervals(df, ["m"], "a", 200, 0).set_index("policy")
    assert out.loc["a", "diff_vs_a"] == 0 and out.loc["a", "diff_ci_low"] == 0
    assert out.loc["b", "diff_vs_a"] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def fleet_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("fleet")
    cfg = root / "configs"
    (cfg / "profiles").mkdir(parents=True)
    real = Path(__file__).parents[1] / "configs"
    (cfg / "base.yaml").write_text((real / "base.yaml").read_text("utf-8"), encoding="utf-8")
    profile = {
        "data": {"start_month": "2023-01", "end_month": "2023-06", "sample_fraction": 1.0},
        "compute": {"threads": 2, "memory_limit": "2GB"},
        "paths": {"data_dir": (root / "data").as_posix(), "reports_dir": (root / "reports").as_posix()},
        "model": {"train_end": "2023-04-30", "calib_end": "2023-05-31"},
        "optimization": {
            "od_months": ["2023-04"], "eval_start": "2023-06-05", "eval_days": 2, "sensitivity_days": 1,
            "calibration_weeks": 4, "scenarios": 3, "fleet_multiplier": 1.0, "fleet_multiplier_grid": [0.5, 1.0],
            "reposition_cost_per_minute": 0.5, "reposition_cost_grid": [0.5, 2.0], "unmet_penalty": 10.0,
            "max_reposition_minutes": 20, "min_pair_trips": 20, "min_service_ratio": 0.5,
            "min_service_grid": [0.5], "low_volume_threshold": 1.0, "zone_capacity_multiple": 3.0,
            "demand_shock_grid": [1.0, 1.5], "min_service_penalty": 100.0,
        },
    }  # fmt: skip
    (cfg / "profiles" / "small.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    settings = load_settings("small", cfg)
    gold = settings.paths.data_dir / "gold" / "small"
    gold.mkdir(parents=True)
    write_gold(synthetic_panel(), gold / "panel.parquet", "panel")
    zones = pd.DataFrame({"LocationID": range(1, Z + 1), "Borough": ["Manhattan", "Queens"] * 131 + ["Bronx"],
                  "Zone": "z", "service_zone": "Boro Zone"})  # fmt: skip
    write_gold(zones, gold / "zones.parquet", "zones")
    od = od_dir(settings)
    zs = range(1, 7)
    pd.DataFrame([(i, j, 50, 8.0 + abs(i - j)) for i in zs for j in zs],
                 columns=["pu", "dest", "trips", "median_minutes"]).to_parquet(od / "od_pairs.parquet")  # fmt: skip
    pd.DataFrame([(i, j, h, 5) for i in zs for j in zs for h in range(24)],
                 columns=["pu", "dest", "hod", "trips"]).to_parquet(od / "od_hourly.parquet")  # fmt: skip
    (od / "od_summary.json").write_text(
        json.dumps({"mean_trip_minutes": 18.0, "mean_wait_minutes": 4.0})
    )
    return settings


def test_scenarios_are_common_random_numbers_from_calibration_only(
    fleet_settings: Settings,
) -> None:
    o = fleet_settings.optimization
    assert o is not None
    from metropulse.od import load_network

    gold = fleet_settings.paths.data_dir / "gold" / "small"
    net = load_network(fleet_settings, pd.read_parquet(gold / "zones.parquet"))
    a = Inputs(pd.read_parquet(gold / "panel.parquet"), o, net, seed=7)
    b = Inputs(pd.read_parquet(gold / "panel.parquet"), o, net, seed=7)
    h = pd.Timestamp("2023-06-05 08:00")
    f = np.ones(Z)
    np.testing.assert_array_equal(a.scenarios(h, f, 5), b.scenarios(h, f, 5))
    assert not np.array_equal(a.scenarios(h, f, 5), a.scenarios(h + np.timedelta64(1, "h"), f, 5))
    assert a.calib_window[1] < str(o.eval_start)
    tampered = pd.read_parquet(gold / "panel.parquet")
    tampered.loc[tampered["hour"] >= pd.Timestamp(o.eval_start), "trips"] *= 50  # the future
    c = Inputs(tampered, o, net, seed=7)
    np.testing.assert_array_equal(a.scenarios(h, f, 5), c.scenarios(h, f, 5))  # errors: past only
    days = [pd.Timestamp(o.eval_start)]
    res, _ = run_experiment(a, days, 1.0, 0.5, 0.5, 1.0, "t")
    assert res.groupby("day")["demand"].nunique().eq(1).all()  # every policy sees the same demand


def test_full_fleet_study_writes_labeled_simulated_artifacts(fleet_settings: Settings) -> None:
    meta = run_fleet_study(fleet_settings)
    out = fleet_settings.paths.reports_dir / "generated" / "synthetic" / "small" / "fleet"
    assert meta["provenance"] == "synthetic" and "unattainable" in meta["oracle"]
    days = pd.read_csv(out / "policy_days.csv")
    assert set(days["policy"]) == {"static_historical", "proportional", "point_forecast_opt",
                                   "uncertainty_aware_opt", "oracle_hindsight"}  # fmt: skip
    assert {"base", "fleet_mult=0.5", "cost=2.0", "shock=1.5", "base_sensitivity_days"} <= set(
        days["experiment"]
    )
    shock = days[days["experiment"] == "shock=1.5"].set_index("policy")["demand"]
    base = days[(days["experiment"] == "base_sensitivity_days")].set_index("policy")["demand"]
    assert (shock / base).round(6).eq(1.5).all()
    diag = pd.read_csv(out / "solver_diagnostics.csv")
    assert (diag["optimal"] == diag["solves"])[diag["policy"] != "none"].all()
    results = (out / "results.md").read_text(encoding="utf-8")
    assert results.count("SIMULATED") >= 1 and "unattainable" in results
    assert len(list((out / "figures").glob("*.png"))) == 8
    ints = pd.read_csv(out / "policy_intervals.csv")
    base_ints = ints[ints["experiment"] == "base"].set_index(["policy", "metric"])["mean"]
    assert np.isfinite(base_ints[("point_forecast_opt", "service_rate_manhattan")])
    assert np.isnan(
        base_ints[("point_forecast_opt", "service_rate_brooklyn")]
    )  # no demand: undefined
    assert (
        "Service rate by borough" in results
        and "n/a" not in results.split("Service rate by borough")[0]
    )


def test_repositioning_minutes_reduce_capacity() -> None:
    net = tiny_network(minutes=10)
    arcs = Arcs.build(net, 20)
    c = net.trips_per_vehicle_hour
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros(Z)
    demand[1] = 20
    plan = solve_allocation(state, demand[None], arcs, c, _params(), np.full(Z, 1e9), np.zeros(Z))
    assert plan.moves.sum() == pytest.approx(20 / (c * 50 / 60), rel=1e-6)  # 9.6, not 20 / c = 8


def test_served_vehicles_follow_od_flows() -> None:
    net = tiny_network()
    flow = np.broadcast_to(np.eye(Z), (24, Z, Z)).copy()
    flow[:, 0, :] = 0
    flow[:, 0, 1] = 1.0  # every trip from zone 1 ends in zone 2
    net = Network(net.travel_minutes, net.observed, flow, net.trips_per_vehicle_hour, net.borough)
    arcs = Arcs.build(net, 20)
    c = net.trips_per_vehicle_hour
    state = np.zeros(Z)
    state[0] = 10
    real = np.zeros(Z)
    real[0] = 5 * c  # keeps exactly 5 vehicles busy for the hour
    h = HourInputs(8, real, real[None], real, state)
    pol = make_policies(arcs, c, _params(), np.full(Z, 1e9), 0.0, np.zeros(Z, dtype=bool))
    res = simulate_day(
        pol["oracle_hindsight"], [h], state, net, arcs, _params(), 0.0, np.zeros(Z, dtype=bool)
    )
    assert res["end_state"][0] == pytest.approx(5) and res["end_state"][1] == pytest.approx(5)


def test_build_od_from_bronze_trips(synth_settings: Settings) -> None:
    from conftest import synthetic_trips
    from metropulse.od import build_od

    o = OptimizationConfig.model_validate({
        "od_months": ["2024-11"], "eval_start": "2024-12-02", "eval_days": 1, "sensitivity_days": 1,
        "calibration_weeks": 1, "scenarios": 1, "fleet_multiplier": 1.0, "fleet_multiplier_grid": [1.0],
        "reposition_cost_per_minute": 0.5, "reposition_cost_grid": [0.5], "unmet_penalty": 10.0,
        "max_reposition_minutes": 20, "min_pair_trips": 1, "min_service_ratio": 0.0,
        "min_service_grid": [0.0], "low_volume_threshold": 1.0, "zone_capacity_multiple": 3.0,
        "demand_shock_grid": [1.0], "min_service_penalty": 100.0,
    })  # fmt: skip
    s = synth_settings.model_copy(update={"optimization": o})
    summary = build_od(s)
    t = synthetic_trips().to_pandas()
    ok = (t["PULocationID"].between(1, 263) & t["DOLocationID"].between(1, 263)
          & t["trip_time"].between(60, 10800) & (t["dropoff_datetime"] >= t["pickup_datetime"]))  # fmt: skip
    assert summary["trips"] == int(ok.sum())  # invalid zone and dropoff-before-pickup rows excluded
    assert 1 <= summary["mean_wait_minutes"] <= 15 and 5 <= summary["mean_trip_minutes"] <= 30
    pairs = pd.read_parquet(od_dir(s) / "od_pairs.parquet")
    assert pairs["trips"].sum() == summary["trips"]


def _heuristic_setup(cost: float) -> tuple[dict, HourInputs, np.ndarray]:  # type: ignore[type-arg]
    net = tiny_network(minutes=10)
    arcs = Arcs.build(net, 20)
    state = np.zeros(Z)
    state[0] = 10  # everything starts in zone 1
    forecast = np.zeros(Z)
    forecast[1] = 30  # the forecast says zone 2 ...
    static = np.zeros(Z)
    static[2] = 10  # ... while historical shares say zone 3
    h = HourInputs(8, forecast, forecast[None], forecast, static)
    p = _params(cost=cost)
    pol = make_policies(
        arcs, net.trips_per_vehicle_hour, p, np.full(Z, 1e9), 0.0, np.zeros(Z, dtype=bool)
    )
    return pol, h, state


def test_heuristics_follow_their_own_targets_when_moving_pays() -> None:
    pol, h, state = _heuristic_setup(cost=0.5)  # 5 per vehicle moved < u * c = 25 per vehicle-hour
    prop = pol["proportional"](state, h)
    static = pol["static_historical"](state, h)
    assert prop.staged[1] == pytest.approx(10) and prop.staged[2] == pytest.approx(0)
    assert static.staged[2] == pytest.approx(10) and static.staged[1] == pytest.approx(0)


def test_heuristics_stay_put_when_moving_costs_more_than_it_is_worth() -> None:
    pol, h, state = _heuristic_setup(cost=100)  # 1000 per vehicle moved > 25
    for name in ("proportional", "static_historical"):
        assert pol[name](state, h).moves.sum() == pytest.approx(0, abs=1e-9)


def test_utilization_is_served_over_vehicle_hours() -> None:
    from metropulse.decision import day_metrics

    net = tiny_network()
    arcs = Arcs.build(net, 20)
    c = net.trips_per_vehicle_hour
    state = np.zeros(Z)
    state[0] = 10
    real = np.zeros(Z)
    real[0] = 5 * c  # 5 of 10 vehicles busy, in each of two hours
    h = HourInputs(8, real, real[None], real, state)
    pol = make_policies(arcs, c, _params(), np.full(Z, 1e9), 0.0, np.zeros(Z, dtype=bool))
    res = simulate_day(
        pol["oracle_hindsight"], [h, h], state, net, arcs, _params(), 0.0, np.zeros(Z, dtype=bool)
    )
    assert res["hours"] == 2  # one hour would hide a missing "per hour" divisor
    m = day_metrics(res, net, _params(), np.zeros(Z, dtype=bool))
    assert m["utilization"] == pytest.approx(0.5) and m["unmet_rate"] == pytest.approx(0.0)


def test_eval_window_with_unusable_hour_is_rejected(fleet_settings: Settings) -> None:
    from metropulse.od import load_network

    o = fleet_settings.optimization
    assert o is not None
    gold = fleet_settings.paths.data_dir / "gold" / "small"
    panel = pd.read_parquet(gold / "panel.parquet")
    bad = panel["hour"] == pd.Timestamp(o.eval_start) + np.timedelta64(3, "h")
    panel.loc[bad, "status"] = "no_data"
    panel.loc[bad, "trips"] = np.nan
    net = load_network(fleet_settings, pd.read_parquet(gold / "zones.parquet"))
    inputs = Inputs(panel, o, net, seed=0)
    with pytest.raises(ValueError, match="no usable data"):
        inputs.day(pd.Timestamp(o.eval_start), 10.0, 1.0, 2)


def test_multi_window_study_labels_days_and_pairs_policies(fleet_settings: Settings) -> None:
    from datetime import date

    from metropulse.config import FleetWindow
    from metropulse.decision import run_fleet_windows

    opt = fleet_settings.optimization
    assert opt is not None
    windows = (FleetWindow(name="weekdays", start=date(2023, 6, 5), days=2),
               FleetWindow(name="weekend", start=date(2023, 6, 10), days=2))  # fmt: skip
    s = fleet_settings.model_copy(update={"optimization": opt.model_copy(update={
        "windows": windows, "window_sensitivity": ("weekdays",), "window_sensitivity_days": 1})})  # fmt: skip
    meta = run_fleet_windows(s)
    assert meta["provenance"] == "synthetic" and [w["window"] for w in meta["windows"]] == [
        "weekdays",
        "weekend",
    ]
    out = s.paths.reports_dir / "generated" / "synthetic" / "small" / "fleet_windows"
    days = pd.read_csv(out / "policy_days.csv")
    base = days[days["experiment"] == "base"]
    assert set(base.loc[base["window"] == "weekend", "day_type"]) == {"weekend"}
    assert set(base["demand_regime"]) <= {"low", "mid", "high"}
    assert base.groupby("day")["demand"].nunique().eq(1).all()  # same demand for every policy (CRN)
    ints = pd.read_csv(out / "policy_intervals.csv")
    assert {"all windows", "window", "day type", "demand regime", "sensitivity"} <= set(
        ints["group"]
    )
    ref = ints[ints["policy"] == "point_forecast_opt"]
    assert (ref["diff_vs_point_forecast_opt"] == 0).all()


@pytest.mark.parametrize(
    "windows, sens",
    [
        ([{"name": "early", "start": "2023-04-10", "days": 2}], []),  # starts inside od_months
        ([{"name": "a", "start": "2023-06-05", "days": 2}], ["missing"]),
    ],
)
def test_window_config_is_validated(windows: list[dict[str, Any]], sens: list[str]) -> None:
    from pydantic import ValidationError

    base = load_settings("study").optimization
    assert base is not None
    cfg = {**base.model_dump(mode="json"), "od_months": ["2023-04"], "eval_start": "2023-06-05",
           "windows": windows, "window_sensitivity": sens}  # fmt: skip
    with pytest.raises(ValidationError):
        OptimizationConfig.model_validate(cfg)
