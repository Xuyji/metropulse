"""Phase 9 (ADR-0021) statistics on constructed data: each test plants a known answer."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metropulse import phase9


def _frame(year: int, model_noise: float, seed: int, level: float = 20.0) -> pd.DataFrame:
    """Ten months of daily rows for 5 zones: target, a model with `model_noise` error and a
    seasonal-naive forecast with a fixed error, so their MAE ratio is known."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(f"{year}-01-01", f"{year}-10-31", freq="D")
    n = len(days) * 5
    y = rng.poisson(level, n).astype(float)
    return pd.DataFrame({"target_date": np.repeat(days.date, 5), "horizon": 1,
                         "target": y, "winner_static": y + rng.normal(0, model_noise, n),
                         "seasonal_naive": y + rng.normal(0, 4.0, n)})  # fmt: skip


def test_skill_ratio_detects_a_model_that_lost_skill_and_not_one_that_did_not() -> None:
    p25 = _frame(2025, 2.0, 0)
    worse = phase9.skill_ratio(_frame(2026, 3.0, 1), p25, "winner_static", 7)
    assert worse["ratio"] > 1.3 and worse["ci_low"] > 1 and worse["p"] < 0.01
    same = phase9.skill_ratio(_frame(2026, 2.0, 2), p25, "winner_static", 7)
    assert same["ci_low"] < 1 < same["ci_high"] and same["p"] > 0.05
    assert worse["p"] >= 1 / (phase9.REPS + 1)  # floored, never an exact zero


def test_coverage_test_flags_under_coverage_only() -> None:
    p = _frame(2026, 1.0, 3)
    rng = np.random.default_rng(4)
    ok = phase9.coverage_test(p, rng.random(len(p)) < 0.8, 0.8, 0)
    assert ok["ci_low"] < 0.8 < ok["ci_high"]
    low = phase9.coverage_test(p, rng.random(len(p)) < 0.7, 0.8, 0)
    assert low["ci_high"] < 0.8 and low["p"] < 0.01


def test_target_shift_pairs_months_by_position_and_sees_a_level_change() -> None:
    p25, p26 = _frame(2025, 1.0, 5), _frame(2026, 1.0, 6, level=26.0)
    t = phase9.target_shift(p26, p25)
    assert list(t["month"]) == list(range(1, 11))
    assert (t["total_change_pct"] > 20).all() and (t["ks_p"] < 0.01).all()
    late = p26[pd.to_datetime(p26["target_date"]) >= pd.Timestamp("2026-03-01")]
    assert phase9.period_month(late["target_date"]).min() == 1  # month 1 = the period's first month


def test_conclusions_read_holm_adjusted_p_values() -> None:
    confirm = {"q1_skill_vs_2025": {"ratio": 1.2}, "q2_adaptive_vs_frozen": {"ratio": 0.98},
               "q3_coverage_80": {"coverage": 0.74, "nominal": 0.8}, "q4_policy_vs_static": {"diff": -2.0}}  # fmt: skip
    adj = {
        "q1_skill_vs_2025": 0.01,
        "q2_adaptive_vs_frozen": 0.2,
        "q3_coverage_80": 0.03,
        "q4_policy_vs_static": 0.06,
    }
    c = phase9.conclusions(confirm, adj)
    assert c == {"q1": "lost skill against 2025", "q2": "no detectable difference", "q3": "under-covers",
                 "q4": "no detectable difference from the no-forecast policy"}  # fmt: skip


def test_reference_period_is_the_holdout_one_year_earlier(tmp_path: Path) -> None:
    from metropulse.config import load_settings

    s = load_settings("extended", Path(__file__).parents[1] / "configs")
    assert phase9.reference_period(s) == (date(2025, 1, 1), date(2025, 10, 31))
    rs = phase9.replay_settings(s)
    assert rs.optimization is not None
    assert [w.start for w in rs.optimization.windows] == [d for _, d in phase9.REPLAY_WINDOWS]
    assert all(w.start.weekday() == 0 for w in rs.optimization.windows)  # Mondays (ADR-0021)
    assert max(rs.optimization.od_months) < "2026-01"  # OD from development months only


def test_a_stage_reruns_only_with_a_recorded_incident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from metropulse.config import load_settings

    s = load_settings("extended", Path(__file__).parents[1] / "configs")
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"reports_dir": tmp_path})})
    phase9._marker(s, "analyse", None)  # first run: nothing to record
    (phase9.out_dir(s) / "analyse_done.json").write_text(json.dumps({"run": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="already ran"):
        phase9._marker(s, "analyse", None)
    phase9._marker(s, "analyse", "crash after the holdout")
    log = json.loads((phase9.out_dir(s) / "incidents.json").read_text("utf-8"))
    assert log[0]["stage"] == "analyse" and log[0]["reason"] == "crash after the holdout"


@pytest.mark.parametrize(("shift", "expected"), [(1.0, 0.0), (3.0, 1.0)])
def test_monitor_replay_keeps_the_frozen_thresholds_and_flags_a_shifted_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shift: float, expected: float
) -> None:
    """The Phase 6 monitor on a stand-in holdout: September 2023 to April 2024 calibrate, June 2024 plays 2026.
    Features in June are shifted, so feature drift must alert; thresholds must equal the frozen ones."""
    from metropulse import phase1, phase6
    from metropulse import probabilistic as pr
    from metropulse.config import load_settings

    s = load_settings("extended", Path(__file__).parents[1] / "configs")
    s = s.model_copy(
        update={
            "paths": s.paths.model_copy(
                update={"reports_dir": tmp_path / "r", "data_dir": tmp_path / "d"}
            )
        }
    )
    monkeypatch.setattr(phase6, "CAL_WEEKS", (date(2023, 9, 4), date(2024, 4, 29)))
    monkeypatch.setattr(phase6, "CAL_DAYS", (date(2023, 9, 4), date(2024, 5, 5)))
    monkeypatch.setattr(phase6, "SAMPLE", 2_000)
    monkeypatch.setattr(phase9, "MONITOR_WEEKS", (date(2024, 6, 3), date(2024, 6, 24)))
    monkeypatch.setattr(phase9, "MONITOR_DAYS", (date(2024, 6, 1), date(2024, 6, 30)))
    rng = np.random.default_rng(0)

    def rows(first: str, last: str, shift: float = 1.0) -> pd.DataFrame:
        t = pd.date_range(first, last, freq="h")
        f = pd.DataFrame(
            {"zone": np.repeat([1, 2, 3], len(t)), "target_time": np.tile(t, 3), "horizon": 1}
        )
        f["target_date"] = f["target_time"].dt.normalize()
        for c in phase6.MONITORED:
            f[c] = rng.gamma(2.0, 5.0, len(f)) * shift
        f["target"] = rng.poisson(10, len(f)).astype(float)
        f["pred"] = f["target"] + rng.normal(0, 2, len(f))
        f["snaive"] = f["target"] + rng.normal(0, 3, len(f))
        f["week"] = f["target_time"].dt.normalize() - pd.to_timedelta(
            f["target_time"].dt.dayofweek, "D"
        )
        return f

    dev = rows("2022-09-01", "2024-05-31 23:00")
    hold = rows("2024-06-01", "2024-06-30 23:00", shift=shift)
    monkeypatch.setattr(
        phase6, "feature_rows", lambda st: dev[["target_time", "target_date", *phase6.MONITORED]]
    )
    monkeypatch.setattr(
        phase6,
        "replay_frame",
        lambda st: dev[dev["target_time"] >= "2023-08-01"].reset_index(drop=True),
    )
    hold = hold.rename(columns={"pred": "winner_static", "snaive": "seasonal_naive"})
    hold.to_parquet(phase1.work_dir(s) / "holdout_predictions.parquet")
    q = np.column_stack([hold["winner_static"] + k for k in (-8, -5, -2, 0, 2, 5, 8)])
    assert q.shape[1] == len(pr.TAUS)
    np.savez(phase1.work_dir(s) / "holdout_quantiles.npz", adaptive=q, frozen=q)
    (phase1.out_dir(s) / "holdout_intervals.json").write_text(
        json.dumps({"point_column": "winner_static"})
    )
    (phase1.out_dir(s) / "holdout.json").write_text("{}")
    # the frozen Phase 6 thresholds: the same functions on the calibration weeks only
    cal_weeks = phase6.mondays(*phase6.CAL_WEEKS)
    fv = phase6.feature_drift_values(phase6.feature_rows(s), cal_weeks, s.seed)
    frozen = {"primary_drift_statistic": "psi",
              "feature_drift": {"psi": phase6.drift_families(fv)["psi"][1]},
              "prediction_drift": {"psi": phase6.family(phase6.prediction_drift_values(phase6.replay_frame(s), cal_weeks, "psi"),
                                                        log_scale=True, floor=phase6.LOG_FLOOR)[1]},
              "feature_missingness": phase6.missingness_family(fv)[1],
              "coverage": {"band": [0.7, 0.95]}, "alert_rates": {"coverage": {"evaluation": 0.0}}}  # fmt: skip
    phase6.out_dir(s).joinpath("phase6_monitor.json").write_text(json.dumps(frozen, default=float))
    res = phase9.monitor_replay(s)
    assert res["thresholds"]["identical"], res["thresholds"]
    tl = pd.read_csv(phase9.out_dir(s) / "monitor_timeline_2026.csv")
    assert set(tl["family"]) >= {"feature_drift", "prediction_drift", "concept_drift", "coverage"}
    assert pd.to_datetime(tl["window"]).min() >= pd.Timestamp(
        "2024-06-03"
    )  # stand-in holdout weeks only
    assert (
        res["alert_rate_2026"]["feature_drift"] == expected
    )  # no shift: no alert; shifted: every week


def test_q4_correction_keeps_the_original_files_and_respects_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from metropulse.config import load_settings

    s = load_settings("extended", Path(__file__).parents[1] / "configs")
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"reports_dir": tmp_path})})
    monkeypatch.setattr(phase9, "run_metadata", lambda _: {"commit": "x"})
    out = phase9.out_dir(s)
    gen = s.paths.reports_dir / "generated" / "synthetic" / s.profile / "phase5"
    gen.mkdir(parents=True, exist_ok=True)
    names = ["static_historical", "lgb_point", "lgb_point_mp"]
    level = dict(zip(names, (2.0e5, 1.8e5, 1.7e5), strict=True))
    rng = np.random.default_rng(0)
    days = pd.DataFrame(
        [{"experiment": "base", "window": w, "policy": n, "day": str(d.date()),
          "total_cost": level[n] + rng.normal(0, 500)}
         for w, start in (("a", "2026-01-05"), ("b", "2026-04-06"))
         for d in pd.date_range(start, periods=14) for n in names]
    )  # fmt: skip
    days.to_csv(out / "policy_days_2026.csv", index=False)
    days.to_csv(gen / "policy_days.csv", index=False)
    old = phase9.policy_pairs(days, days, names, s.seed).assign(p=0.0001)
    old.to_csv(out / "policy_pairs.csv", index=False)
    q4 = old[old["policy"] == "lgb_point_mp"].iloc[0].to_dict()
    confirm = {
        "q1_skill_vs_2025": {"ratio": 1.0, "p": 0.9},
        "q2_adaptive_vs_frozen": None,
        "q3_coverage_80": {"coverage": 0.8, "nominal": 0.8, "p": 0.5},
        "q4_policy_vs_static": {k: q4[k] for k in ("diff", "p")},
    }
    for name, body in {
        "policy_2026": {"policies": names, "q4_policy": "lgb_point_mp"},
        "analyse_done": {},
        "phase9_summary": {"confirmatory": confirm, "holm_adjusted_p": {}, "conclusions": {}},
    }.items():
        (out / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")
    before = {f.name: f.read_bytes() for f in out.iterdir()}

    with pytest.raises(RuntimeError, match="--incident"):
        phase9.correct_q4(s)
    res = phase9.correct_q4(s, "test reason")

    # two 14-day windows are four clusters, so no p below 2/2^4
    assert res["corrected"]["confirmatory"]["p"] == pytest.approx(0.125)
    assert res["as_run"]["confirmatory"]["p"] == 0.0001
    assert res["corrected"]["conclusions"]["q4"].startswith("no detectable")
    assert {n: (out / n).read_bytes() for n in before} == before
    assert json.loads((out / "incidents.json").read_text("utf-8"))[-1]["stage"] == "q4"
    with pytest.raises(RuntimeError, match="already been applied"):
        phase9.correct_q4(s, "again")
