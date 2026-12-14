"""Phase 3 aggregation (ADR-0015) on tiny synthetic trip files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from metropulse import policy
from metropulse.config import Settings
from test_research import study_settings  # noqa: F401  (fixture)

ZONES = pd.DataFrame({"LocationID": [4, 12, 41, 7, 61, 132],
                      "Borough": ["Manhattan", "Manhattan", "Manhattan", "Queens", "Brooklyn", "Queens"]})  # fmt: skip


def _trips(month: str, fee: bool) -> pd.DataFrame:
    day = pd.Timestamp(f"{month}-10 08:00")
    rows = [  # (pu, do, wait_min, trip_s, miles)
        (4, 12, 5, 600, 1.0),  # toll zone -> toll zone: treated, within
        (4, 61, 7, 1800, 6.0),  # toll zone -> Brooklyn: treated, not within
        (7, 61, 4, 1200, 4.0),  # Queens -> Brooklyn: control, within
        (7, 4, 6, 1500, 5.0),  # Queens -> toll zone: charged flow, but no unit (pickup outside)
        (41, 7, 3, 900, 3.0),  # Manhattan north -> Queens: spillover
        (132, 61, 9, 2400, 15.0),  # JFK -> Brooklyn: airport spillover
        (7, 61, -3, 30, 0.1),  # recording errors: negative wait, 30 s trip
        (7, 61, 400, 99999, 50.0),
    ]
    d = pd.DataFrame(
        rows, columns=["PULocationID", "DOLocationID", "wait", "trip_time", "trip_miles"]
    )
    d["pickup_datetime"] = day
    d["request_datetime"] = day - pd.to_timedelta(d["wait"], unit="m")
    d["trip_time"] = d["trip_time"].astype("int64")
    if fee:
        d["cbd_congestion_fee"] = [1.5, 1.5, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0]
    return d.drop(columns="wait")


@pytest.fixture
def two_months(study_settings: Settings, tmp_path: Path) -> Settings:  # noqa: F811
    s = study_settings.model_copy(update={
        "paths": study_settings.paths.model_copy(update={"data_dir": tmp_path / "data"}),
        "data": study_settings.data.model_copy(update={"start_month": "2024-12", "end_month": "2025-01"})})  # fmt: skip
    bronze = s.paths.data_dir / "bronze"
    (bronze / "external" / "raw" / "policy").mkdir(parents=True)
    (bronze / "external" / "raw" / "policy" / "cbd_taxi_zones.csv").write_text(
        '"Taxi Zone","Polygon"\n"4","x"\n"12","x"\n'
    )
    for month, fee in (
        ("2024-12", False),
        ("2025-01", True),
    ):  # the fee column exists from 2025 only
        _trips(month, fee).to_parquet(bronze / f"{s.data.dataset}_tripdata_{month}.parquet")
    return s


def test_aggregate_assigns_units_and_filters_errors(two_months: Settings) -> None:
    info = policy.aggregate(two_months, ZONES)
    assert info["months"] == 2 and info["trips"] == 16
    u = pd.read_parquet(policy.policy_dir(two_months) / "units.parquet")
    jan = u[pd.to_datetime(u["date"]) == pd.Timestamp("2025-01-10")].set_index(["pu", "kind"])
    assert jan.loc[(4, "treated"), "trips"] == 2
    assert jan.loc[(7, "control"), "trips"] == 3  # includes the two error rows (they are trips)
    assert jan.loc[(7, "control"), "wait_p50"] == pytest.approx(
        4
    )  # errors excluded from the median
    assert jan.loc[(7, "control"), "within_miles"] == pytest.approx(4.0)
    assert jan.loc[(4, "treated"), "within_miles"] == pytest.approx(
        1.0
    )  # only the trip ending in the zone
    assert (41, "spill_mn") in jan.index and (132, "spill_air") in jan.index
    assert not any(k == (7, "treated") for k in jan.index)  # Queens -> toll zone has no unit

    f = pd.read_parquet(policy.policy_dir(two_months) / "flows.parquet")
    fee = f.groupby(f["date"].astype(str).str[:7])["fee_trips"].sum()
    assert fee["2024-12"] == 0 and fee["2025-01"] == 3
    assert set(f["do_class"]) == {
        "cbd",
        "outer",
    }  # every destination here is a toll zone or outer zone


def test_aggregate_never_reads_2026(study_settings: Settings, tmp_path: Path) -> None:  # noqa: F811
    s = study_settings.model_copy(update={"data": study_settings.data.model_copy(update={"start_month": "2025-11", "end_month": "2026-10"})})  # fmt: skip
    assert policy.study_months(s) == ["2025-11", "2025-12"]
    assert policy.study_months(s, policy.EXTENSION)[-1] == "2026-10"


def test_the_extension_needs_the_holdout_and_leaves_the_main_study_alone(
    two_months: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from metropulse import phase1

    s = two_months.model_copy(
        update={
            "paths": two_months.paths.model_copy(
                update={"reports_dir": two_months.paths.data_dir / "reports"}
            )
        }
    )
    monkeypatch.setattr(policy, "MAIN", policy.Study("phase3", "2024-12"))
    later = policy.Study("phase3_later", "2025-01")
    policy.aggregate(s, ZONES, policy.MAIN)
    with pytest.raises(RuntimeError, match="after the holdout"):
        policy.aggregate(s, ZONES, later)
    holdout = phase1.out_dir(s) / "holdout.json"
    holdout.write_text("{}", encoding="utf-8")
    assert policy.aggregate(s, ZONES, later)["months"] == 2
    # the later month is now cached beside the main study's files, and must not leak into it
    assert policy.aggregate(s, ZONES, policy.MAIN)["months"] == 1
    main = pd.read_parquet(policy.policy_dir(s) / "flows.parquet")
    assert pd.to_datetime(main["date"]).max() < pd.Timestamp("2025-01-01")


def _synthetic_aggregates(
    s: Settings, effect: float, seed: int = 0, study: policy.Study = policy.MAIN
) -> pd.DataFrame:
    """Daily units and flows for 2023-2025 with a known effect on the treated kind."""
    import json

    import numpy as np

    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", study.end, freq="D")
    spec = ([(z, "Manhattan", "treated") for z in (4, 12, 13, 45, 48, 50, 68, 79)]
            + [(z, b, "control") for z, b in ((33, "Brooklyn"), (65, "Brooklyn"), (66, "Brooklyn"), (97, "Brooklyn"),
                                               (61, "Brooklyn"), (17, "Brooklyn"), (7, "Queens"), (82, "Queens"),
                                               (95, "Queens"), (129, "Queens"), (69, "Bronx"), (78, "Bronx"),
                                               (168, "Bronx"), (169, "Bronx"), (206, "Staten Island"), (221, "Staten Island"))]
            + [(z, "Manhattan", "spill_mn") for z in (41, 42, 43)] + [(z, "Queens", "spill_air") for z in (132, 138)])  # fmt: skip
    zones = pd.DataFrame([(z, b) for z, b, _ in spec], columns=["LocationID", "Borough"])
    day_shock = rng.normal(0, 0.05, len(days))
    rows, flows = [], []
    for z, _, kind in spec:
        level = rng.uniform(4, 7)
        season = 0.1 * np.sin(2 * np.pi * days.dayofyear / 365.25) * (2 if kind == "treated" else 1)
        eff = effect * ((kind == "treated") & (days >= policy.POLICY_START))
        lam = np.exp(level + season + day_shock + eff + rng.normal(0, 0.03, len(days)))
        trips = rng.poisson(lam)
        rows.append(pd.DataFrame({"date": days.date, "pu": z, "kind": kind, "trips": trips,
                                  "trips_overnight": rng.poisson(lam * 0.1), "wait_p50": rng.uniform(4, 6, len(days)),
                                  "dur_p50_s": rng.uniform(900, 1100, len(days)), "within_miles": trips * 2.0,
                                  "within_hours": trips * 0.2}))  # fmt: skip
        flows.append(pd.DataFrame({"date": days.date, "pu": z, "do_class": "cbd" if kind == "treated" else "outer",
                                   "overnight": False, "trips": trips,
                                   "fee_trips": np.where(days >= policy.POLICY_START, trips if kind == "treated" else 0, 0),
                                   "fee_sum": 0.0}))  # fmt: skip
    out = policy.policy_dir(s, study)
    pd.concat(rows, ignore_index=True).to_parquet(out / "units.parquet")
    pd.concat(flows, ignore_index=True).to_parquet(out / "flows.parquet")
    (out / "aggregate.json").write_text(json.dumps({"cbd_zones": [4, 12, 13, 45, 48, 50, 68, 79]}))
    raw = s.paths.data_dir / "bronze" / "external" / "raw" / "policy"
    raw.mkdir(parents=True, exist_ok=True)
    months = pd.date_range("2024-01-01", "2025-08-01", freq="MS")
    (raw / "cbd_speeds.json").write_text(json.dumps([{"month": m.isoformat(), "zone": z, "zonal_speed": str(v)}
                                                     for m in months for z, v in (("CBD", 8.0 + (m.year == 2025)), ("Greater NYC", 16.0))]))  # fmt: skip
    return zones


def test_analysis_recovers_a_known_effect_end_to_end(
    two_months: Settings, monkeypatch: pytest.MonkeyPatch, api_store: Any
) -> None:
    from metropulse import policy_analysis as pa

    monkeypatch.setattr(pa, "HEADLINE_REPS", 199)
    monkeypatch.setattr(pa, "CHECK_REPS", 99)
    s = two_months.model_copy(
        update={
            "paths": two_months.paths.model_copy(
                update={"reports_dir": two_months.paths.data_dir / "reports"}
            )
        }
    )
    zones = _synthetic_aggregates(s, effect=-0.08)
    res = pa.run(s, zones)
    assert res["primary"]["ci_low"] <= -0.08 <= res["primary"]["ci_high"]
    assert res["primary"]["wild_p"] < 0.05
    assert res["sample"]["treated_zones"] == 8 and res["sample"]["control_zones"] == 16
    assert res["checks"]["placebo_date_2024_01_07"]["wild_p"] > 0.05
    assert (
        res["checks"]["spillover_manhattan_north"]["ci_low"]
        <= 0
        <= res["checks"]["spillover_manhattan_north"]["ci_high"]
    )
    assert (
        res["dr_did"]["supported"] is False
    )  # treated zones are separated from controls on these covariates
    assert res["descriptive"]["mta_speed_change_2025_vs_2024_pct"]["CBD"] == pytest.approx(12.5)
    assert res["language"]["label"] in {"causal estimate", "difference-in-differences association"}
    assert set(res["language"]["conditions"]) == {"parallel_trends_not_rejected", "anticipation_clean", "placebo_date_clean",
                                                  "placebo_geography_clean", "weekend_sign_agrees"}  # fmt: skip
    from metropulse import policy_report

    report = policy_report.write_report(s).read_text("utf-8")
    for section in (
        "## Summary",
        "## 3. Methodology",
        "### Estimated effects",
        "## 5. Assumption tests",
        "## 7. Limitations",
    ):
        assert section in report
    assert "nan" not in report  # every number rendered
    assert len(list((pa.out_dir(s) / "figures").glob("*.png"))) == 6

    # the dashboard's Policy page renders this real pipeline output without errors (ADR-0020)
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(api_store, "reports", s.paths.reports_dir / "generated")
    monkeypatch.setattr(api_store, "monitoring_profile", s.profile)
    monkeypatch.delenv("METROPULSE_API_URL", raising=False)
    st.cache_data.clear()
    page = Path(__file__).parents[1] / "app" / "views" / "policy.py"
    at = AppTest.from_file(str(page), default_timeout=120).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    assert any(res["language"]["label"] in h.value for h in at.header)
    text = " ".join(m.value for m in at.markdown) + " ".join(str(x.value) for x in at.metric)
    assert "nan" not in text.lower(), text[:500]


def test_extension_analysis_and_report_use_the_last_year(
    two_months: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from metropulse import policy_analysis as pa
    from metropulse import policy_report

    monkeypatch.setattr(pa, "HEADLINE_REPS", 99)
    monkeypatch.setattr(pa, "CHECK_REPS", 49)
    s = two_months.model_copy(
        update={
            "paths": two_months.paths.model_copy(
                update={"reports_dir": two_months.paths.data_dir / "reports"}
            )
        }
    )
    ext = policy.EXTENSION
    res = pa.run(s, _synthetic_aggregates(s, effect=-0.08, study=ext), ext)
    assert res["period"] == ["2023-01-01", "2026-10-31"]
    held = res["persistence"]  # the planted effect is the same in both years, zero in 2023
    assert held["change"]["ci_low"] <= 0 <= held["change"]["ci_high"]
    assert held["2026"]["coef"] == pytest.approx(-0.08, abs=0.02)
    assert held["change"]["coef"] == pytest.approx(held["2026"]["coef"] - held["2025"]["coef"])
    yoy = pd.read_csv(pa.out_dir(s, ext) / "yoy_by_flow_class.csv")
    assert "change_2026_vs_2024_pct" in yoy
    assert res["descriptive"]["mta_speed_change_2026_vs_2024_pct"] == {}
    report = policy_report.write_report(s, ext).read_text("utf-8")
    assert (
        "nan" not in report and "has no 2026 months" in report and "Did the gap persist" in report
    )
    assert not (s.paths.reports_dir / "generated" / "actual" / s.profile / "phase3").exists()


def _passing_results() -> dict[str, Any]:
    ok = {"coef": -0.05, "ci_low": -0.08, "ci_high": -0.02, "wild_p": 0.4}
    return {"primary": {"coef": -0.05}, "parallel_trends": {"wild_bootstrap_p": 0.3},
            "checks": {"anticipation_window_dropped": dict(ok), "placebo_date_2024_01_07": dict(ok),
                       "placebo_geography_downtown_brooklyn": dict(ok), "weekends_only": dict(ok)}}  # fmt: skip


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        (None, []),
        (("parallel_trends", "wild_bootstrap_p", 0.01), ["parallel_trends_not_rejected"]),
        (("anticipation_window_dropped", "ci_high", -0.06), ["anticipation_clean"]),
        (("placebo_date_2024_01_07", "wild_p", 0.01), ["placebo_date_clean"]),
        (("placebo_geography_downtown_brooklyn", "wild_p", 0.02), ["placebo_geography_clean"]),
        (("weekends_only", "coef", 0.03), ["weekend_sign_agrees"]),
    ],
)
def test_causal_language_rule(change: tuple[str, str, float] | None, failed: list[str]) -> None:
    from metropulse.policy_analysis import language_verdict

    res = _passing_results()
    if change:
        where, key, value = change
        target = res["parallel_trends"] if where == "parallel_trends" else res["checks"][where]
        target[key] = value
    v = language_verdict(res)
    assert v["failed"] == failed
    assert v["label"] == (
        "causal estimate" if not failed else "difference-in-differences association"
    )


def test_eligibility_uses_the_analysed_column_and_placebo_stops_at_announcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from metropulse import policy_analysis as pa

    days = pd.date_range("2024-06-01", "2025-03-31", freq="D")
    rows = [(d, z, k, t, o) for d in days for z, k, t, o in ((1, "treated", 100, 20), (2, "treated", 100, 1),
                                                           (3, "control", 100, 20), (4, "control", 100, 30))]  # fmt: skip
    u = pd.DataFrame(rows, columns=["date", "pu", "kind", "trips", "trips_overnight"])
    assert set(pa.zone_panel(u, "treated")["zone"]) == {1, 2, 3, 4}
    assert set(pa.zone_panel(u, "treated", value="trips_overnight", min_daily=5)["zone"]) == {
        1,
        3,
        4,
    }  # zone 2: 1 a night
    seen: list[pd.Timestamp] = []

    def record(p: pd.DataFrame, *a: object, **k: object) -> dict[str, object]:
        seen.append(p["date"].max())
        return {}

    monkeypatch.setattr(pa, "did", record)
    pa._placebo_date(pa.zone_panel(u, "treated"), 0)
    assert seen[0] < policy.ANNOUNCED


def test_aggregation_sql_is_deterministic_across_thread_counts(tmp_path: Path) -> None:
    """Phase 10 audit: approx_quantile gave thread-dependent medians (0.7% apart on real data);
    the daily medians must not depend on the machine's thread setting."""
    import duckdb

    rng = np.random.default_rng(0)
    n = 400_000
    t0 = pd.Timestamp("2025-03-01")
    pickup = t0 + pd.to_timedelta(rng.integers(0, 28 * 86400, n), "s")
    trips = pd.DataFrame({"pickup_datetime": pickup,
                          "request_datetime": pickup - pd.to_timedelta(rng.gamma(2, 150, n), "s"),
                          "PULocationID": rng.integers(1, 7, n), "DOLocationID": rng.integers(1, 7, n),
                          "trip_time": rng.integers(60, 3600, n), "trip_miles": rng.gamma(2, 2, n)})  # fmt: skip
    src = tmp_path / "fhvhv_tripdata_2025-03.parquet"
    trips.to_parquet(src, row_group_size=20_000)
    _, units = policy._sql(src, [1, 2], ZONES, has_fee=False)
    out = []
    for threads in (1, 8):
        con = duckdb.connect()
        con.execute(f"SET threads={threads}")
        out.append(con.execute(units).df())  # the query fixes its own row order
    pd.testing.assert_frame_equal(out[0], out[1])
