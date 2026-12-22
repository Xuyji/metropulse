"""Phase 4 runner (ADR-0016): schedule, selection rule, comparisons, and the stages end to end."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from metropulse import phase1, phase4, phase4_analysis
from metropulse import probabilistic as pr
from metropulse.config import Settings, load_settings
from test_experiments import _geojson
from test_phase1 import phase1_settings  # noqa: F401  (fixture)
from test_research import study_settings  # noqa: F401  (fixture)


def test_schedule_for_the_extended_profile() -> None:
    first, eval_start, eval_end, qr_start = phase4.schedule(load_settings("extended"))
    assert (first, eval_start, eval_end, qr_start) == (
        date(2024, 1, 1),
        date(2025, 1, 1),
        date(2025, 12, 1),
        date(2024, 12, 1),
    )
    assert eval_end <= date(2025, 12, 31)  # never the 2026 holdout


def _table(cov: dict[tuple[str, str, str], float], wis: dict[str, float]) -> pd.DataFrame:
    rows = []
    for m in ["static", *phase4.CANDIDATES]:
        for (sl, val) in (("all", "all"), ("near_holiday", "yes"), ("regime", "holiday"), ("regime", "normal"),
                          ("observed_severe_weather", "yes"), ("unusual_demand_day", "yes")):  # fmt: skip
            rows.append({"method": m, "slice": sl, "value": val, "cov_80": cov.get((m, sl, val), 0.80),
                         "wis": wis.get(m, 10.0)})  # fmt: skip
    return pd.DataFrame(rows)


def _comps(high: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"method": m, "fw_ci_high": high.get(m, 1.01)} for m in phase4.CANDIDATES])


@pytest.mark.parametrize(
    ("cov", "wis", "high", "winner"),
    [
        ({}, {}, {}, "static"),  # nothing clearly better
        ({}, {"geo": 9.0}, {"geo": 0.98}, "geo"),
        (
            {("geo", "all", "all"): 0.77},
            {"geo": 9.0},
            {"geo": 0.98},
            "static",
        ),  # under-covers overall
        (
            {("geo", "near_holiday", "yes"): 0.83},
            {"geo": 9.0},
            {"geo": 0.98},
            "static",
        ),  # off near holidays
        (
            {("geo", "observed_severe_weather", "yes"): 0.70},
            {"geo": 9.0},
            {"geo": 0.98},
            "static",
        ),  # worse in a regime
        (
            {},
            {"geo": 9.0, "aci": 8.5},
            {"geo": 0.98, "aci": 0.97},
            "aci",
        ),  # several pass: lowest WIS
    ],
)
def test_selection_rule(cov: dict[tuple[str, str, str], float], wis: dict[str, float], high: dict[str, float],
                        winner: str) -> None:  # fmt: skip
    _, got = phase4.decide(_table(cov, wis), _comps(high))
    assert got == winner


def test_wis_comparison_interval() -> None:
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=200, freq="D")
    base = rng.uniform(90, 110, len(days))
    rows = [{"method": "static", "day": d, "wis": b} for d, b in zip(days, base, strict=True)]
    rows += [
        {"method": "geo", "day": d, "wis": b * 0.9 * rng.uniform(0.98, 1.02)}
        for d, b in zip(days, base, strict=True)
    ]
    rows += [
        {"method": "nb", "day": d, "wis": b * rng.uniform(0.9, 1.1)}
        for d, b in zip(days, base, strict=True)
    ]
    c = phase4.compare_wis(pd.DataFrame(rows), 0).set_index("method").to_dict("index")
    assert c["geo"]["fw_ci_high"] < 1 and c["geo"]["wis_ratio"] == pytest.approx(0.9, abs=0.01)
    assert c["nb"]["fw_ci_low"] < 1 < c["nb"]["fw_ci_high"]


def test_unusual_demand_days() -> None:
    hours = pd.date_range("2025-01-01", "2025-03-31 23:00", freq="h")
    p = pd.DataFrame({"hour": hours, "trips": 100})
    p.loc[p["hour"].dt.normalize() == pd.Timestamp("2025-03-05"), "trips"] = 130
    assert phase4.unusual_demand_days(p) == {pd.Timestamp("2025-03-05")}


def test_phase4_stages_end_to_end(phase1_settings: Settings) -> None:  # noqa: F811
    s = phase1_settings
    geo: dict[str, Any] = _geojson()
    phase4.run_predict(s, geo)
    _, eval_start, _, _ = phase4.schedule(s)
    assert (phase4.work_dir(s) / f"quantiles_{eval_start:%Y-%m}.parquet").exists()
    summary = phase4.run_evaluate(s)
    assert (
        summary["winner"] in {"static", *phase4.CANDIDATES} and summary["test_period_used"] is False
    )
    overall = pd.read_csv(phase4.out_dir(s) / "overall.csv", index_col=0)
    assert {"static", "nb", "nb_conformal", "regime", "geo", "weighted", "aci", "qr", "cqr"} <= set(
        overall.index
    )
    assert overall["wis"].notna().all() and overall["cov_80"].between(0, 1).all()
    if summary["winner"] in phase4.RESIDUAL_METHODS - {"aci"}:
        zone = phase4.run_bands(s)
        pooled = (zone["cov_80"] * zone["rows"]).sum() / zone["rows"].sum()
        assert abs(pooled - overall.loc[summary["winner"], "cov_80"]) < 1e-9
    assert (
        json.loads((phase4.out_dir(s) / "phase4_summary.json").read_text("utf-8"))["winner"]
        == summary["winner"]
    )
    assert phase4.adopted_method(s) == summary["winner"]

    an = phase4_analysis.run_anomaly(s)
    rates = pd.read_csv(phase4.out_dir(s) / "anomaly_flag_rates.csv")
    assert rates["flag_rate"].between(0, 1).all() and 0 <= an["ordinary_flag_rate"] <= 1
    inj = pd.read_csv(phase4.out_dir(s) / "anomaly_injection_SIMULATED.csv")
    big = inj[(inj["segment"] == "all") & (inj["factor"] == 2.0)]["recall"].to_numpy(float)[0]
    small = inj[(inj["segment"] == "all") & (inj["factor"] == 1.5)]["recall"].to_numpy(float)[0]
    assert big >= small  # a larger anomaly is not harder to detect
    # every residual method the rule can adopt must run the anomaly stage, not only this winner
    summary_path = phase4.out_dir(s) / "phase4_summary.json"
    saved = summary_path.read_text("utf-8")
    for method in sorted(phase4.RESIDUAL_METHODS - {summary["winner"]}):
        summary_path.write_text(
            json.dumps({**json.loads(saved), "winner": method}), encoding="utf-8"
        )
        assert 0 <= phase4_analysis.run_anomaly(s)["ordinary_flag_rate"] <= 1, method
    summary_path.write_text(saved, encoding="utf-8")
    phase4_analysis.run_anomaly(s)
    rng = np.random.default_rng(0)
    for k, name in enumerate(("select_selection_2025-02-01", "select_selection_2025-05-01")):
        days = pd.date_range(f"2025-0{2 + 3 * k}-01", periods=28 * 24, freq="h")
        y = rng.poisson(20, len(days)).astype(float)
        pd.DataFrame({"fold": name, "zone": 1, "horizon": 1, "target_time": days, "target_date": days.date,
                      "target": y, "segment": "10_50_per_h", "near_holiday": False, "borough_name": "Queens",
                      "good": y + rng.normal(0, 2, len(y)), "bad": y + rng.normal(0, 8, len(y))}
                     ).to_parquet(phase1.work_dir(s) / f"{name}.parquet")  # fmt: skip
    t = phase4_analysis.run_tradeoff(s)
    tp = pd.read_csv(phase4.out_dir(s) / "tradeoff_point_models.csv").set_index("candidate")
    assert t["point_models"] == 2 and tp["mae"].to_dict()["good"] < tp["mae"].to_dict()["bad"]
    report = Path(phase4_analysis.write_report(s)).read_text("utf-8")
    assert "SIMULATED" in report and summary["winner"] in report


def test_holdout_intervals_use_only_residuals_already_observed(study_settings: Settings) -> None:  # noqa: F811
    rng = np.random.default_rng(0)
    times = pd.date_range("2023-01-01", "2023-03-31 23:00", freq="h")
    rows = pd.DataFrame([(z, t, h) for z in range(1, 7) for t in times for h in (1, 24)],
                        columns=["zone", "target_time", "horizon"])  # fmt: skip
    rows["target_date"] = rows["target_time"].dt.date
    rows["pred"] = rng.uniform(5, 50, len(rows))
    rows["target"] = rng.poisson(rows["pred"]).astype(float)
    rows["borough_name"] = np.where(rows["zone"] % 2, "Manhattan", "Queens")
    rows["segment"] = "10_50_per_h"
    jan = rows["target_time"] < pd.Timestamp("2023-02-01")
    calib = phase4._interval_rows(study_settings, rows[jan].reset_index(drop=True))
    test = rows[~jan].reset_index(drop=True)
    march = (test["target_time"] >= pd.Timestamp("2023-03-01")).to_numpy()
    base = phase4.holdout_intervals(study_settings, "nb_conformal", calib, test)
    unseen = (
        test.copy()
    )  # targets in the 24 h before March: not observed by March's first 24-h forecast
    late = (unseen["target_time"] > pd.Timestamp("2023-03-01") - pd.Timedelta(hours=24)) & ~march
    unseen.loc[late, "target"] *= 50
    assert np.array_equal(
        base[march], phase4.holdout_intervals(study_settings, "nb_conformal", calib, unseen)[march]
    )
    seen = test.copy()  # earlier February targets were observed: they must count
    seen.loc[(seen["target_time"] < pd.Timestamp("2023-02-20")).to_numpy(), "target"] *= 50
    adaptive_seen = phase4.holdout_intervals(study_settings, "nb_conformal", calib, seen)
    assert not np.array_equal(base[march], adaptive_seen[march])
    # frozen calibration (ADR-0021): development rows only, so observed holdout targets never count
    frozen = phase4.holdout_intervals(study_settings, "nb_conformal", calib, test, adaptive=False)
    frozen_seen = phase4.holdout_intervals(
        study_settings, "nb_conformal", calib, seen, adaptive=False
    )
    np.testing.assert_array_equal(frozen, frozen_seen)
    assert not np.array_equal(frozen_seen[march], adaptive_seen[march])


def test_tail_pvalues_are_roughly_uniform_when_the_model_is_right() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    mu = rng.uniform(5, 40, 2 * n)
    rows = pd.DataFrame({"pred": mu, "target": rng.poisson(mu).astype(float), "horizon": 1,
                         "segment": "10_50_per_h", "zone": 1})  # fmt: skip
    hist, test = rows.iloc[:n].reset_index(drop=True), rows.iloc[n:].reset_index(drop=True)
    q = pr.nb_conformal(hist, test)
    for method in ("static", "nb_conformal", "nb", "qr"):
        p = phase4_analysis.tail_pvalues(method, hist, test, q, np.random.default_rng(2))
        assert p.min() > 0 and p.max() <= 1, method  # a p-value of 0 would claim certainty
        rate = float((p < 0.05).mean())
        assert 0.02 < rate < 0.09, (
            method,
            rate,
        )  # near the nominal 5% (discrete counts, coarse tails)
        flags = float((p < 0.01).mean())
        assert 0.005 < flags < 0.02, (method, flags)  # the anomaly flag: nominal 1% false alarms


def test_quantile_tails_are_continuous_monotone_and_never_reach_zero() -> None:
    q = np.array([[10.0, 12, 15, 18, 21, 24, 26]])
    y = np.linspace(-20, 200, 4401)  # far into both tails
    cdf, sf = phase4_analysis._quantile_tails(np.repeat(q, len(y), axis=0), y)
    assert (np.diff(sf) < 0).all() and (np.diff(cdf[y < 18]) > 0).all()  # no flat, clipped tail
    assert sf.min() > 0 and cdf.min() > 0  # p = 2 min(cdf, sf) never claims certainty
    knots = np.sort(q[0]) + 1e-3 * np.arange(7)
    at, _ = phase4_analysis._quantile_tails(np.repeat(q, 7, axis=0), knots)
    np.testing.assert_allclose(at, pr.TAUS, atol=1e-9)  # passes through every knot
