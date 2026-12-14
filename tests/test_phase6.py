"""Phase 6 monitor families, slices, lifecycle replay, API route and dashboard section
(synthetic data; ADR-0018)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from metropulse import drift, lifecycle, phase6
from metropulse.config import Settings, load_settings

rng = np.random.default_rng(3)


def _weekly(values: np.ndarray, comps: int) -> pd.DataFrame:
    weeks = phase6.all_weeks()
    return pd.DataFrame([{"window": w, "component": f"f{c}", "value": values[i, c]}
                         for i, w in enumerate(weeks) for c in range(comps)])  # fmt: skip


def test_family_threshold_is_set_on_calibration_and_flags_a_real_shift() -> None:
    n = len(phase6.all_weeks())
    null = rng.normal(size=(n, 9))
    _, info = phase6.family(_weekly(null, 9), log_scale=False, floor=1e-9)
    assert info["calibration_windows"] == 43
    assert info["calibration_alert_rate"] <= 0.1 and info["evaluation_alert_rate"] <= 0.15
    shifted = null.copy()
    shifted[43:, 4] += 8  # one feature drifts in 2025
    fam2, info2 = phase6.family(_weekly(shifted, 9), log_scale=False, floor=1e-9)
    assert info2["threshold"] == pytest.approx(info["threshold"])  # thresholds come from 2024 only
    ev = fam2[fam2["phase"] == "evaluation"]
    assert ev["alert"].all() and (ev["top_component"] == "f4").all()


def test_one_past_blip_in_a_near_constant_component_does_not_blind_the_family() -> None:
    n = len(phase6.all_weeks())
    v = rng.normal(size=(n, 9))
    v[:, 8] = 0.0
    v[5, 8] = 1 / 168  # e.g. a missing share, non-zero only in a 2024 daylight-saving week
    v[60:, 3] += 6  # a real drift in another component in 2025
    fam, info = phase6.family(_weekly(v, 9), log_scale=False, floor=1e-5)
    assert info["threshold"] < 10
    assert fam.loc[fam["window"] >= phase6.all_weeks()[60], "alert"].mean() > 0.9


def test_primary_statistic_prefers_psi_within_the_tie_margin() -> None:
    v = pd.DataFrame(
        {"method": ["psi", "js", "wasserstein", "ks"], "detection_rate": [0.80, 0.84, 0.5, 0.6]}
    )
    assert phase6.primary_statistic(v) == "psi"
    v.loc[1, "detection_rate"] = 0.90
    assert phase6.primary_statistic(v) == "js"


def _rows(weeks: list[pd.Timestamp], degrade: tuple[str, int, int] | None = None) -> pd.DataFrame:
    """degrade: (borough, horizon, first degraded week index)."""
    out = []
    for w in weeks:
        for b in ("Bronx", "Queens", "Manhattan"):
            for h in (1, 6):
                y = rng.poisson(20, 168).astype(float)
                noise = 4.0 if degrade and (b, h) == degrade[:2] and w >= weeks[degrade[2]] else 2.0
                out.append(pd.DataFrame({"week": w, "borough_name": b, "horizon": h, "segment": "10_50_per_h",
                                         "hour_period": "midday_10_15", "near_holiday": False, "target": y,
                                         "pred": y + rng.normal(0, noise, 168), "snaive": y + rng.normal(0, 5, 168)}))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def test_slice_degradation_is_flagged_and_marked_silent_without_an_aggregate_alert() -> None:
    weeks = phase6.all_weeks()
    rows = _rows(weeks, degrade=("Bronx", 1, 60))
    s, info = phase6.slice_flags(rows, pd.Series(False, index=weeks))
    bad = s[(s["slice"] == "borough_horizon:Bronx/1") & (s["week"] >= weeks[60])]
    assert bad["flag"].mean() > 0.9 and bad["silent"].all()
    others = s[s["slice"] != "borough_horizon:Bronx/1"]
    assert others.loc[others["phase"] == "calibration", "flag"].mean() < 0.05
    assert info["silent_weeks_evaluation"] >= len(bad) - 1
    loud, _ = phase6.slice_flags(
        rows, pd.Series(True, index=weeks)
    )  # every week had an aggregate alert
    assert loud["flag"].any() and not loud["silent"].any()


# ---------------------------------------------------------------- lifecycle on a synthetic year


def _frame(challenger_sd: float = 3.0) -> pd.DataFrame:
    hours = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")
    parts = []
    for z in (1, 2, 3):
        y = rng.poisson(30, len(hours)).astype(float)
        parts.append(pd.DataFrame({
            "zone": z, "horizon": 1, "origin": hours - pd.Timedelta(hours=1), "target_time": hours,
            "target_date": hours.date, "target": y, "snaive": y + rng.normal(0, 6, len(hours)),
            "champion": y + rng.normal(0, 4, len(hours)), "challenger": y + rng.normal(0, challenger_sd, len(hours)),
            "borough_name": "Queens" if z < 3 else "Bronx", "hour_period": "midday_10_15", "near_holiday": False}))  # fmt: skip
    f = pd.concat(parts, ignore_index=True)
    f["monthly"] = f["champion"]
    f["week"] = f["target_time"].dt.normalize() - pd.to_timedelta(
        f["target_time"].dt.dayofweek, unit="D"
    )
    f.attrs["challenger"] = "lgb_test"
    return f


def _cal_from(
    frame: pd.DataFrame, col: str = "champion", arl: float = phase6.TARGET_ARL_DAYS
) -> dict[str, Any]:
    daily = phase6.daily_concept(frame.assign(pred=frame[col]))
    z = (daily["log_skill"] - daily["log_skill"].mean()) / daily["log_skill"].std()
    h, _ = drift.cusum_limit(z.to_numpy(float), phase6.CUSUM_K, arl)
    return {"concept_drift": {"log_skill": {"calibration_mean": float(daily["log_skill"].mean()),
                                            "calibration_sd": float(daily["log_skill"].std()), "h": h}}}  # fmt: skip


@pytest.fixture(scope="module")
def p6(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("p6")
    cfg = root / "configs"
    (cfg / "profiles").mkdir(parents=True)
    real = Path(__file__).parents[1] / "configs"
    (cfg / "base.yaml").write_text((real / "base.yaml").read_text("utf-8"), encoding="utf-8")
    profile = {"data": {"start_month": "2023-01", "end_month": "2023-06", "sample_fraction": 1.0},
               "compute": {"threads": 2, "memory_limit": "2GB"},
               "paths": {"data_dir": (root / "data").as_posix(), "reports_dir": (root / "reports").as_posix()},
               "model": {"train_end": "2023-04-30", "calib_end": "2023-05-31"}}  # fmt: skip
    (cfg / "profiles" / "small.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    return load_settings("small", cfg)


def test_retraining_is_recommended_when_skill_degrades_and_the_refit_helps() -> None:
    f = _frame()
    # a long run length rules out false alarms here, so the test is about timing, not luck
    cal = _cal_from(f[f["target_time"] < pd.Timestamp("2025-06-01")], arl=20_000)
    late = (f["target_time"] >= pd.Timestamp("2025-07-01")).to_numpy()
    f.loc[late, "champion"] = f.loc[late, "target"] + rng.normal(0, 7, late.sum())  # the model ages
    good = (f["target"] + rng.normal(0, 4, len(f))).to_numpy()
    refits: list[date] = []

    def refit(origin: date) -> np.ndarray:
        refits.append(origin)
        return good

    pred, events = lifecycle.retrain_backtest(f, f, cal, refit)
    assert refits and refits[0] in (
        date(2025, 7, 1),
        date(2025, 8, 1),
    )  # first month start after the alarm
    assert all(e["refit_origin"] is None or e["refit_origin"] >= "2025-07-01" for e in events)
    after = f["target_time"] >= pd.Timestamp(refits[0])
    assert (
        np.abs(pred[after] - f.loc[after, "target"]).mean()
        < np.abs(f.loc[after, "champion"] - f.loc[after, "target"]).mean()
    )


def test_better_challenger_is_promoted_and_a_broken_one_is_rolled_back(p6: Settings) -> None:
    f = _frame(challenger_sd=2.5)
    cal = _cal_from(f, "challenger")
    gates = pd.Series(True, index=phase6.mondays(*phase6.EVAL_WEEKS))
    run = lifecycle.champion_challenger(p6, f, cal, gates, "replay")
    assert run["promoted_at"] is not None and run["rolled_back_at"] is None
    assert [e["kind"] for e in run["events"]][:4] == ["register", "promote", "register", "promote"]
    drill = lifecycle.champion_challenger(p6, f, cal, gates, "drill", force_week=3, drill=True)
    assert drill["rolled_back_at"] is not None and drill["events"][-1]["kind"] == "rollback"
    assert 14 <= drill["rollback_delay_days"] <= 14 + 7 * lifecycle.GUARD_WEEKS
    control = lifecycle.champion_challenger(p6, f, cal, gates, "drill_control", force_week=3)
    assert control["rolled_back_at"] is None


def test_failed_data_gate_blocks_promotion(p6: Settings) -> None:
    f = _frame(challenger_sd=2.5)
    cal = _cal_from(f, "challenger")
    blocked = pd.Series(False, index=phase6.mondays(*phase6.EVAL_WEEKS))
    run = lifecycle.champion_challenger(p6, f, cal, blocked, "blocked")
    assert run["promoted_at"] is None


# ---------------------------------------------------------------- API and dashboard


def write_phase6_outputs(d: Path) -> None:
    """A small, complete set of Phase 6 outputs with the columns the API and page read."""
    d.mkdir(parents=True, exist_ok=True)
    weeks = phase6.all_weeks()[:6]
    summary = {"provenance": "evaluation", "alpha_per_family_week": 1 / 26, "primary_drift_statistic": "psi",
               "concept_drift": {"log_skill": {"h": 4.1, "estimated_arl_days": 190.0}},
               "coverage": {"band": [0.76, 0.84], "method_monitored": "static"},
               "alert_rates": {"feature_drift": {"calibration": 0.02, "evaluation": 0.1}}}  # fmt: skip
    (d / "phase6_monitor.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame([{"family": "feature_drift", "window": w, "statistic": 1.0, "threshold": 3.0, "alert": i == 5,
                   "phase": "calibration" if i < 4 else "evaluation"} for i, w in enumerate(weeks)]).to_csv(d / "alert_timeline.csv", index=False)  # fmt: skip
    pd.DataFrame([{"window": w, "statistic": 1.0, "top_component": "y_origin", "threshold": 3.0, "alert": False,
                   "phase": "calibration", "method": "psi"} for w in weeks]).to_csv(d / "feature_drift_families.csv", index=False)  # fmt: skip
    pd.DataFrame({"day": pd.date_range("2024-03-04", periods=10), "log_skill_z": 0.1, "log_skill_cusum": 0.5,
                  "log_skill_alarm": [False] * 9 + [True], "bias_z": 0.0, "bias_cusum": 0.0, "bias_alarm": False}).to_csv(d / "concept_daily.csv", index=False)  # fmt: skip
    pd.DataFrame({"window": weeks, "coverage": 0.8, "statistic": 0.1, "threshold": 2.0, "alert": False,
                  "phase": "calibration"}).to_csv(d / "coverage_weekly.csv", index=False)  # fmt: skip
    pd.DataFrame({"window": weeks, "statistic": 0.1, "top_component": "missing_share", "threshold": 2.0,
                  "alert": False, "phase": "calibration"}).to_csv(d / "completeness_weekly.csv", index=False)  # fmt: skip
    pd.DataFrame({"window": ["2024-01"], "statistic": 0.1, "top_component": "rejected_rate", "threshold": 2.0,
                  "alert": False, "phase": "calibration"}).to_csv(d / "validity_monthly.csv", index=False)  # fmt: skip
    pd.DataFrame({"week": weeks[:1], "slice": ["hour_period:night_0_5"], "log_skill": [0.3], "p": [0.001],
                  "flag": [True], "silent": [True]}).to_csv(d / "slice_flags.csv", index=False)  # fmt: skip
    pd.DataFrame({"week": weeks, "zone_days": 100, "flagged": 2}).to_csv(
        d / "anomalies_weekly.csv", index=False
    )
    pd.DataFrame({"month": ["2024-01", "2024-02"], "added": [None, "cbd_congestion_fee"], "removed": None,
                  "retyped": None, "gate_pass": True}).to_csv(d / "schema.csv", index=False)  # fmt: skip
    pd.DataFrame({"feature": ["y_origin"], "compared": [44000], "mismatches": [0], "max_abs_diff": [0.0]}).to_csv(d / "skew.csv", index=False)  # fmt: skip
    pd.DataFrame({"injection": ["unit_x1.1"], "method": ["psi"], "detection_rate": [0.9]}).to_csv(d / "method_comparison.csv", index=False)  # fmt: skip


def test_monitoring_route_is_503_until_built_then_serves_evaluation_data(
    api_store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient

    from metropulse.api.main import app

    monkeypatch.setattr(api_store, "phase6", tmp_path / "phase6")
    client = TestClient(app)
    assert client.get("/monitoring").status_code == 503
    write_phase6_outputs(tmp_path / "phase6")
    r = client.get("/monitoring")
    assert r.status_code == 200, r.text
    body = r.json()
    assert (
        body["provenance"] == "evaluation" and body["summary"]["primary_drift_statistic"] == "psi"
    )
    assert (
        body["schema_months"][1]["added"] == "cbd_congestion_fee"
        and body["schema_months"][0]["added"] is None
    )
    assert body["gates"] == [] and body["lifecycle"] == {}  # later stages not run yet


def test_observability_page_renders_the_phase6_section(
    api_store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    write_phase6_outputs(tmp_path / "phase6")
    monkeypatch.setattr(api_store, "phase6", tmp_path / "phase6")
    monkeypatch.delenv("METROPULSE_API_URL", raising=False)
    st.cache_data.clear()
    page = Path(__file__).parents[1] / "app" / "views" / "observability.py"
    at = AppTest.from_file(str(page), default_timeout=120).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    headers = [h.value for h in at.header]
    assert "Monitoring replay 2024-2025 (Phase 6)" in headers
    assert any("Concept drift" in s.value for s in at.subheader)


def test_missing_gate_results_fail_closed(p6: Settings) -> None:
    f = _frame(challenger_sd=2.5)
    run = lifecycle.champion_challenger(
        p6, f, _cal_from(f, "challenger"), pd.Series(dtype=bool), "no_gates"
    )
    assert run["promoted_at"] is None


def test_weekly_data_gate_combines_completeness_validity_schema_and_skew(p6: Settings) -> None:
    out = phase6.out_dir(p6)
    weeks = phase6.mondays(date(2025, 1, 6), date(2025, 2, 24))
    pd.DataFrame({"window": weeks, "alert": [False] * len(weeks)}).to_csv(
        out / "completeness_weekly.csv", index=False
    )
    pd.DataFrame({"window": ["2025-01", "2025-02"], "alert": [False, True]}).to_csv(
        out / "validity_monthly.csv", index=False
    )
    (out / "phase6_monitor.json").write_text(
        json.dumps({"schema_gate_pass": True, "skew_mismatches": 0}), encoding="utf-8"
    )
    g = lifecycle.weekly_data_gates(p6)
    assert (
        g[pd.DatetimeIndex(g.index).month == 1].all()
        and not g[pd.DatetimeIndex(g.index).month == 2].any()
    )  # February's validity alert
    (out / "phase6_monitor.json").write_text(
        json.dumps({"schema_gate_pass": True, "skew_mismatches": 3}), encoding="utf-8"
    )
    assert not lifecycle.weekly_data_gates(p6).any()  # any skew blocks every week


def test_gates_read_the_latest_window_not_the_most_severe(p6: Settings) -> None:
    """The family files are saved in order of severity; the gates are about the last window."""
    out = phase6.out_dir(p6)
    fams = {
        "completeness_weekly": ["2025-12-22", "2025-12-15"],
        "validity_monthly": ["2025-12", "2025-11"],
    }
    for name, (last, worst) in fams.items():
        pd.DataFrame(
            {
                "window": [last, worst],
                "statistic": [1.0, 9.0],
                "threshold": 5.0,
                "alert": [False, True],
            }
        ).to_csv(out / f"{name}.csv", index=False)
    weeks = phase6.mondays(date(2025, 11, 24), date(2025, 12, 22))
    pd.DataFrame({"window": weeks, "coverage": 0.8, "alert": [True] + [False] * 4}).sort_values(
        "alert"
    ).to_csv(out / "coverage_weekly.csv", index=False)
    (out / "phase6_monitor.json").write_text(
        json.dumps({"schema_gate_pass": True, "skew_mismatches": 0}), encoding="utf-8"
    )
    (out / "phase6_lifecycle.json").write_text(
        json.dumps(
            {"final_comparison": {"ratio": 0.99, "fw_ci_high": 0.995}, "final_slices_worse": []}
        ),
        encoding="utf-8",
    )
    g = lifecycle.gates(p6).set_index("gate")
    assert g["pass"].all(), g
    assert g.loc["validity_last_month", "evidence"] == "statistic 1.00 vs 5.00"
