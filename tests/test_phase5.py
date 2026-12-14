"""Phase 5 tests: forecast plumbing, point-in-time use, statistics and an end-to-end run
(synthetic panel and network; outputs are SIMULATED by design)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from gold_io import write_gold
from metropulse import phase4, phase5, phase5_analysis
from metropulse import probabilistic as pr
from metropulse.config import Settings, load_settings
from metropulse.features import wide
from metropulse.od import od_dir
from test_fleet import Z
from test_research import synthetic_panel

MULT = np.array([0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6])


def test_pit_round_trip_monotone_and_floored() -> None:
    rng = np.random.default_rng(0)
    q = np.sort(rng.gamma(2, 5, (50, 7)), axis=1)
    y = rng.gamma(2, 5, 50) * rng.choice([0.2, 1, 3], 50)  # includes values beyond the knots
    v = phase5.to_pit(q, y)
    np.testing.assert_allclose(phase5.from_pit(q, v), y, rtol=1e-9, atol=1e-9)
    grid = np.linspace(-0.5, 1.5, 41)
    out = phase5.from_pit(np.broadcast_to(q[0], (41, 7)), grid)
    assert (np.diff(out) >= -1e-12).all() and (out >= 0).all()
    np.testing.assert_allclose(phase5.from_pit(q, np.full(50, 0.5)), q[:, 3] + 3e-3)


def test_freshest_admissible_horizon() -> None:
    assert [phase5.horizon_for(k) for k in (0, 1, 5, 6, 23)] == [1, 6, 6, 24, 24]
    with pytest.raises(ValueError):
        phase5.horizon_for(24)


def test_holm_and_pareto_mask() -> None:
    assert phase5_analysis.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    x, y = np.array([1.0, 2, 3, 2.5]), np.array([3.0, 2, 1, 2.5])
    assert phase5_analysis.pareto_mask(x, y).tolist() == [True, True, True, False]


def _decide(
    rows: Sequence[tuple[str, float, float, float, float]], p: float = 1e-4
) -> dict[str, object]:
    """rows: (policy, diff, ci_low, ci_high, solve seconds per hour); every pair gets p-value `p`."""
    pairs = pd.DataFrame([(pol, phase5_analysis.PRIMARY, d, lo, hi, p, 21) for pol, d, lo, hi, _ in rows],
                         columns=["policy", "metric", "diff", "ci_low", "ci_high", "p", "days"])  # fmt: skip
    base = pd.DataFrame([(p, s) for p, *_, s in rows] + [("lgb_point", 0.1)],
                        columns=["policy", "solve_seconds_mean"])  # fmt: skip
    return phase5_analysis.decide(base, pairs)


def test_decide_adopts_only_a_clearly_cheaper_fast_non_oracle_policy() -> None:
    clear = _decide([("lgb_cvar", -5, -8, -2, 1.0), ("lgb_stochastic", -3, -6, -1, 1.0)])
    assert clear["adopted_policy"] == "lgb_cvar"
    crossing = _decide([("lgb_cvar", -5, -9, 1, 1.0)])
    assert crossing["adopted_policy"] == "lgb_point" and "contains zero" in str(crossing["reason"])
    worse = _decide([("lgb_cvar", 2, 1, 3, 1.0)])
    assert worse["adopted_policy"] == "lgb_point"
    oracle = _decide([("oracle_hindsight", -50, -60, -40, 0.1), ("lgb_cvar", 2, 1, 3, 1.0)])
    assert oracle["adopted_policy"] == "lgb_point"
    slow = _decide([("lgb_stochastic_mp", -9, -12, -6, 61.0), ("lgb_cvar", -1, -2, -0.5, 1.0)])
    assert slow["adopted_policy"] == "lgb_cvar" and slow["excluded_slow"] == ["lgb_stochastic_mp"]
    # picked as the cheapest of 4, so p must clear 0.05 / 4 = 0.0125, not 0.05 (winner's curse)
    four = [("lgb_cvar", -5, -8, -2, 1.0), ("lgb_stochastic", -3, -6, -1, 1.0),
            ("lgb_robust_box", -1, -4, 2, 1.0), ("median_4wk", 4, 1, 7, 1.0)]  # fmt: skip
    assert _decide(four, p=0.02)["adopted_policy"] == "lgb_point"
    assert "Bonferroni" in str(_decide(four, p=0.02)["reason"])
    assert _decide(four, p=0.01)["adopted_policy"] == "lgb_cvar"


def test_paired_uses_matched_days_and_detects_a_shift() -> None:
    days = pd.date_range("2025-01-06", periods=28).strftime("%Y-%m-%d")
    rng = np.random.default_rng(1)
    b = pd.DataFrame({"window": "w", "day": days, "m": rng.normal(0, 1, 28)})
    a = b.assign(m=b["m"] - 0.5)
    r = phase5_analysis.paired(a, b, "m", seed=0, reps=999)
    assert r["diff"] == pytest.approx(-0.5) and r["ci_high"] < 0 and r["clusters"] == 4
    assert r["p"] == 2 / 16 == r["p_floor"]  # 4 clusters: 16 sign patterns, exact, 2 as extreme
    same = phase5_analysis.paired(b, b, "m", seed=0, reps=999)
    assert same["diff"] == 0 and same["p"] == 1.0


def test_sign_flip_p_never_reports_below_what_the_test_can_give() -> None:
    rng = np.random.default_rng(0)
    contrib = np.full(13, -1.0 / 13)  # every cluster agrees: only the observed and mirror count
    exact = phase5_analysis.sign_flip_p(contrib, -1.0, rng, reps=9999)  # 8192 <= 9999: enumerated
    assert exact == 2 / 2**13
    # 14 clusters, 9,999 draws: sampled, and 1/10,000 would sit below the attainable 2/2^14
    contrib = np.full(14, -1.0 / 14)
    for seed in range(40):
        p = phase5_analysis.sign_flip_p(contrib, -1.0, np.random.default_rng(seed), reps=9999)
        assert p >= 2 / 2**14
    # costs near 1e5: rounding must not drop the observed pattern or its mirror (gave p = 0)
    for seed in range(100):
        r = np.random.default_rng(seed)
        sums, n = -r.uniform(1e5, 9e5, 10), r.integers(5, 8, 10)
        obs = sums.sum() / n.sum()
        assert phase5_analysis.sign_flip_p(sums / n.sum(), obs, r, reps=9999) == 2 / 2**10


# ---------------------------------------------------------------- end to end


def _fake_predictions(settings: Settings, panel: pd.DataFrame) -> None:
    """Phase 4-shaped files: point = same hour last week (admissible at every horizon)."""
    y = wide(panel, "trips").reindex(columns=range(1, Z + 1)).fillna(0.0)
    last_week = y.shift(168).fillna(0.0)
    for m in ("2023-05", "2023-06"):
        times = last_week.loc[m].index
        rows = []
        for h in phase5.HORIZONS:
            block = pd.Series(last_week.loc[m].stack(), name="pred").reset_index()
            block.columns = ["target_time", "zone", "pred"]
            rows.append(block.assign(horizon=h))
        point = pd.concat(rows, ignore_index=True).fillna(0.0)
        point = point[point["target_time"].isin(times)].reset_index(drop=True)
        point.to_parquet(phase4.work_dir(settings) / f"point_{m}.parquet")
        q = pd.DataFrame({f"q{t}": point["pred"] * k + k for t, k in zip(pr.TAUS, MULT, strict=True)},
                         index=point.index)  # fmt: skip
        q.to_parquet(phase4.work_dir(settings) / f"quantiles_{m}.parquet")


@pytest.fixture(scope="module")
def p5(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("p5")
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
            "od_months": ["2023-04"], "eval_start": "2023-06-05", "eval_days": 1, "sensitivity_days": 1,
            "calibration_weeks": 4, "scenarios": 3, "fleet_multiplier": 1.0, "fleet_multiplier_grid": [1.0],
            "reposition_cost_per_minute": 0.5, "reposition_cost_grid": [0.5], "unmet_penalty": 10.0,
            "max_reposition_minutes": 20, "min_pair_trips": 20, "min_service_ratio": 0.5,
            "min_service_grid": [0.5], "low_volume_threshold": 1.0, "zone_capacity_multiple": 3.0,
            "demand_shock_grid": [1.0], "min_service_penalty": 100.0,
            "windows": [{"name": "winter_2025", "start": "2023-06-05", "days": 2},
                        {"name": "summer_2025", "start": "2023-06-12", "days": 1},
                        {"name": "year_end_2025", "start": "2023-06-19", "days": 1}],
        },
    }  # fmt: skip
    (cfg / "profiles" / "small.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    settings = load_settings("small", cfg)
    gold = settings.paths.data_dir / "gold" / "small"
    gold.mkdir(parents=True)
    panel = synthetic_panel()
    write_gold(panel, gold / "panel.parquet", "panel")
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
    _fake_predictions(settings, panel)
    return settings


def _window(
    settings: Settings, preds: pd.DataFrame | None = None, panel: pd.DataFrame | None = None
) -> phase5.Window:
    from metropulse.od import load_network

    gold = settings.paths.data_dir / "gold" / "small"
    panel = pd.read_parquet(gold / "panel.parquet") if panel is None else panel
    net = load_network(settings, pd.read_parquet(gold / "zones.parquet"))
    assert settings.optimization is not None
    w = settings.optimization.windows[0]
    if preds is None:
        return phase5.Window(settings, panel, net, w)
    orig = phase5.load_predictions

    def fake(settings: Settings, first: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return preds[(preds["target_time"] >= first) & (preds["target_time"] < end)]

    phase5.load_predictions = fake
    try:
        return phase5.Window(settings, panel, net, w)
    finally:
        phase5.load_predictions = orig


def test_plans_use_only_forecasts_issued_before_the_hour(p5: Settings) -> None:
    t = pd.Timestamp("2023-06-05 10:00")
    win = _window(p5)
    preds = phase5.load_predictions(p5, pd.Timestamp("2023-05-01"), pd.Timestamp("2023-07-01"))
    issued_late = preds["target_time"] - pd.to_timedelta(preds["horizon"], "h") >= t  # origin >= t
    tampered = preds.copy()
    qcols = [str(c) for c in preds.columns if str(c).startswith("q")]
    tampered.loc[issued_late, ["pred", *qcols]] *= 100
    late = _window(p5, tampered)
    np.testing.assert_array_equal(win.fc.lgb(t, 6), late.fc.lgb(t, 6))
    np.testing.assert_array_equal(win.fc.box(t, 6), late.fc.box(t, 6))
    np.testing.assert_array_equal(win.fc.scenarios(t, 6, 5), late.fc.scenarios(t, 6, 5))
    # and the forecasts that were issued in time do matter
    early = preds.copy()
    early.loc[~issued_late, "pred"] += 1
    assert not np.array_equal(win.fc.lgb(t, 6), _window(p5, early).fc.lgb(t, 6))


def test_missing_forecast_for_a_zone_with_data_is_refused(p5: Settings) -> None:
    preds = phase5.load_predictions(p5, pd.Timestamp("2023-05-01"), pd.Timestamp("2023-07-01"))
    gap = (preds["zone"] == 2) & (preds["target_time"] == pd.Timestamp("2023-06-05 10:00"))
    with pytest.raises(ValueError, match="no horizon-"):
        _window(p5, preds[~gap])
    absent = preds["zone"] == 200  # a zone with no data may lack forecasts
    _window(p5, preds[~absent])
    # an hour with no observed demand anywhere (the DST fall-back hour): nothing to forecast
    hour = pd.Timestamp("2023-05-20 01:00")  # inside the window's 4 calibration weeks
    panel = pd.read_parquet(p5.paths.data_dir / "gold" / "small" / "panel.parquet")
    panel.loc[panel["hour"] == hour, "status"] = "dst_overlap"
    _window(p5, preds[preds["target_time"] != hour], panel)
    # in the planning days the lookahead plans on every hour, so a forecast is still required
    plan = pd.Timestamp("2023-06-05 10:00")
    panel.loc[panel["hour"] == plan, "status"] = "dst_overlap"
    with pytest.raises(ValueError, match="no horizon-"):
        _window(p5, preds[(preds["target_time"] != hour) & (preds["target_time"] != plan)], panel)


def test_scenarios_are_crn_and_calibrated_on_the_past_only(p5: Settings) -> None:
    t = pd.Timestamp("2023-06-05 10:00")
    win = _window(p5)
    np.testing.assert_array_equal(win.fc.scenarios(t, 3, 5), win.fc.scenarios(t, 3, 5))
    assert not np.array_equal(
        win.fc.scenarios(t, 3, 5), win.fc.scenarios(t + pd.Timedelta(hours=1), 3, 5)
    )
    panel = pd.read_parquet(p5.paths.data_dir / "gold" / "small" / "panel.parquet")
    panel.loc[panel["hour"] >= pd.Timestamp("2023-06-05"), "trips"] *= 50  # the future
    np.testing.assert_array_equal(
        win.fc.scenarios(t, 3, 5), _window(p5, panel=panel).fc.scenarios(t, 3, 5)
    )
    assert win.fc.n_cal == 4 * 168


def test_end_to_end_identical_inputs_and_labelled_outputs(
    p5: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def small(base: phase5.Cfg) -> list[tuple[str, phase5.Cfg, tuple[str, ...]]]:
        b = dataclasses.replace(base, S=4, S_mp=2, H=2)
        r = dataclasses.replace
        return [
            ("base", b, tuple(phase5.POLICIES)),
            ("shock=city_up", r(b, shock="city_up"), phase5.CORE),
            ("rho=0.0", r(b, rho=0.0), ("lgb_point", "lgb_stochastic")),
            ("pareto_w=2.0", r(b, plan_cost=2.0), ("median_4wk", "lgb_point")),
            ("pareto_lam=0.0", r(b, lam=0.0), ("lgb_cvar",)),
        ]

    monkeypatch.setattr(phase5, "experiments", small)
    assert phase5.run_simulations(p5) == {"tasks": 3 + 4 * 3, "ran": 15}
    assert phase5.run_simulations(p5)["ran"] == 0  # cached: a stopped run resumes
    rows, hourly = phase5.load_results(p5)
    base = rows[rows["experiment"] == "base"]
    assert base.groupby(["window", "day"])["demand"].nunique().eq(1).all()
    shocked = rows[rows["experiment"] == "shock=city_up"]
    m = shocked.merge(base, on=["window", "day", "policy"])
    np.testing.assert_allclose(m["demand_x"], 1.2 * m["demand_y"])
    assert (rows["non_optimal_solves"] == 0).all() and (rows["capacity_violations"] == 0).all()
    assert base.loc[base["policy"] == "oracle_hindsight", "forecast_mae"].eq(0).all()
    lp = base[base["policy"] != "static_historical"]  # planners meet the low-volume requirement
    assert lp["min_service_violations"].eq(0).all()
    static = base[base["policy"] == "static_historical"]
    assert static["min_service_violations"].gt(0).any()  # the requirement binds in these data
    assert len(hourly) == 24 * len(rows)
    summary = phase5_analysis.run_analysis(p5)
    assert summary["provenance"] == "synthetic"
    assert summary["decision"]["adopted_policy"] not in phase5.ORACLES
    out = phase5_analysis.out_dir(p5)
    report = (out / "phase5_report.md").read_text("utf-8")
    assert "SIMULATED" in report and "hindsight" in report
    hyp = pd.read_csv(out / "hypotheses.csv")
    assert len(hyp) == 7 and (hyp["p_holm"] >= hyp["p"]).all()
    assert pd.read_csv(out / "pareto.csv")["nondominated"].any()


def test_policy_replay_simulates_new_windows_from_given_forecasts(
    p5: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 9 (ADR-0021): the 2026 replay machinery on the synthetic windows. Needs the base
    results and decision of the end-to-end test above."""
    from datetime import date

    from metropulse import phase1, phase9

    monkeypatch.setattr(
        phase9, "REPLAY_WINDOWS", (("w1", date(2023, 6, 5)), ("w2", date(2023, 6, 12)))
    )
    monkeypatch.setattr(phase9, "REPLAY_DAYS", 1)
    monkeypatch.setattr(phase9, "REPLAY_OD_MONTHS", ("2023-04",))
    monkeypatch.setattr(phase9, "REPLAY_OD", "od")  # the fixture's network
    preds = phase5.load_predictions(p5, pd.Timestamp("2023-05-01"), pd.Timestamp("2023-07-01"))
    seen: list[pd.DataFrame] = []

    def given(st: Settings) -> pd.DataFrame:
        seen.append(preds)
        return preds

    monkeypatch.setattr(phase9, "replay_predictions", given)
    phase1.out_dir(p5).joinpath("holdout.json").write_text("{}", encoding="utf-8")
    res = phase9.policy_replay(p5)
    assert seen and res["provenance"] == "synthetic"
    days = pd.read_csv(phase9.out_dir(p5) / "policy_days_2026.csv")
    assert set(days["window"]) == {"w1", "w2"} and set(days["policy"]) == set(res["policies"])
    assert days.groupby(["window", "day"])["demand"].nunique().eq(1).all()  # identical inputs
    pairs = pd.read_csv(phase9.out_dir(p5) / "policy_pairs.csv")
    assert set(pairs["year"]) == {2025, 2026}  # the replay next to the development results
    assert {"diff", "ci_low", "ci_high", "p"} <= set(res["confirmatory"])
    with pytest.raises(RuntimeError, match="already ran"):
        phase9.policy_replay(p5)
    # a stopped run resumes from windows built from the same inputs, and recomputes any other
    (phase9.out_dir(p5) / "policy_done.json").unlink()
    w1 = phase9.work_dir(p5) / "replay_w1.parquet"
    w2_key = phase9.work_dir(p5) / "replay_w2.key"
    before = w1.stat().st_mtime_ns
    w2_key.write_text("stale", encoding="utf-8")
    phase9.policy_replay(p5)
    assert w1.stat().st_mtime_ns == before and w2_key.read_text("utf-8") != "stale"
    again = pd.read_csv(phase9.out_dir(p5) / "policy_days_2026.csv")
    timing = [c for c in days.columns if "seconds" in c]  # wall-clock: differs on a recompute
    pd.testing.assert_frame_equal(days.drop(columns=timing), again.drop(columns=timing))


def test_cached_results_are_rerun_when_their_inputs_change(
    p5: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def one(base: phase5.Cfg) -> list[tuple[str, phase5.Cfg, tuple[str, ...]]]:
        return [("base", dataclasses.replace(base, S=3, H=2), ("lgb_point", "median_4wk"))]

    monkeypatch.setattr(phase5, "experiments", one)
    first = phase5.run_simulations(p5)
    assert first["ran"] == 3 and phase5.run_simulations(p5)["ran"] == 0
    monkeypatch.setattr(
        phase5,
        "experiments",
        lambda b: [("base", dataclasses.replace(b, S=4, H=2), ("lgb_point", "median_4wk"))],
    )
    with pytest.raises(FileNotFoundError, match="stale"):
        phase5.load_results(p5)
    assert phase5.run_simulations(p5)["ran"] == 3  # settings changed: every task reruns
    pred = phase4.work_dir(p5) / "point_2023-06.parquet"
    pd.read_parquet(pred).to_parquet(pred)  # same forecasts, rewritten: treated as new inputs
    assert phase5.run_simulations(p5)["ran"] == 3


def test_tasks_run_in_separate_worker_processes(p5: Settings) -> None:
    """The --jobs path: run_task must pickle and run in a spawned process (Windows)."""
    for f in phase5.sim_dir(p5).glob("base__summer_2025.*"):
        f.unlink()
    with ProcessPoolExecutor(2) as ex:
        path = ex.submit(phase5.run_task, p5, "base", "summer_2025").result()
    assert path.exists() and path.with_suffix(".json").exists()
    assert phase5.is_current(p5, "base", "summer_2025")
