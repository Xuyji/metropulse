"""Phase 3 aggregation (ADR-0015) on tiny synthetic trip files."""

from __future__ import annotations

from pathlib import Path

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
