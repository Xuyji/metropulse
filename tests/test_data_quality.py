"""Phase 6 data-quality monitors: schema evolution, completeness, validity, skew (ADR-0018)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from metropulse import data_quality as dq
from metropulse.features import build_features
from test_research import synthetic_panel

BASE = {"hvfhs_license_num": pa.string(), "request_datetime": pa.timestamp("us"),
        "on_scene_datetime": pa.timestamp("us"), "pickup_datetime": pa.timestamp("us"),
        "dropoff_datetime": pa.timestamp("us"), "PULocationID": pa.int64(), "DOLocationID": pa.int64(),
        "trip_miles": pa.float64(), "trip_time": pa.int64(), "base_passenger_fare": pa.float64()}  # fmt: skip


def _file(path: Path, fields: dict[str, pa.DataType]) -> Path:
    pq.write_table(pa.table({k: pa.array([], type=t) for k, t in fields.items()}), path)
    return path


def test_schema_report_fails_contract_breaks_and_reports_evolution(tmp_path: Path) -> None:
    files = {
        "2024-01": _file(tmp_path / "a.parquet", BASE),
        "2024-02": _file(tmp_path / "b.parquet", {**BASE, "PULocationID": pa.int32(), "cbd_congestion_fee": pa.float64()}),
        "2024-03": _file(tmp_path / "c.parquet", {**{k: v for k, v in BASE.items() if k != "trip_time"}, "mystery": pa.int8()}),
        "2024-04": _file(tmp_path / "d.parquet", {**BASE, "trip_miles": pa.string()}),
    }  # fmt: skip
    r = pd.DataFrame(dq.schema_report(files)).set_index("month")
    assert (
        r.loc["2024-01", "gate_pass"] and r.loc["2024-02", "gate_pass"]
    )  # int64 -> int32: same family
    assert r.loc["2024-02", "retyped"] == "PULocationID" and r.loc["2024-02", "unknown_new"] == ""
    assert not r.loc["2024-03", "gate_pass"] and r.loc["2024-03", "missing_required"] == "trip_time"
    assert r.loc["2024-03", "unknown_new"] == "mystery"
    assert (
        not r.loc["2024-04", "gate_pass"]
        and r.loc["2024-04", "incompatible_required"] == "trip_miles"
    )


def test_completeness_counts_missing_zone_hours_and_silent_zones() -> None:
    panel = synthetic_panel()
    zones = np.arange(1, 7)
    week = pd.Timestamp("2023-02-06")
    full = {
        "present_share": 1.0,
        "missing_zone_hours": 0.0,
        "silent_zones": 0.0,
        "empty_hours": 0.0,
    }
    assert dq.completeness(panel, week, zones) == full
    gone = panel[~((panel["zone"] == 2) & (panel["hour"] >= week))]
    c = dq.completeness(gone, week, zones)
    assert (
        c["silent_zones"] == 1.0 and c["present_share"] == 5 / 6 and c["missing_zone_hours"] == 168
    )
    # 2023-03-12 02:00 does not exist (daylight saving): not a missing hour
    assert dq.completeness(panel, pd.Timestamp("2023-03-06"), zones) == full


def test_validity_rates_come_from_the_warehouse_report() -> None:
    run = {"monthly": [{"month": "2024-01", "input_rows": 1000, "accepted_rows": 990, "rej_a": 6, "rej_b": 4,
                        "wait_over_1h": 20}]}  # fmt: skip
    v = dq.validity_monthly(run)
    assert v.loc[0, "rejected_rate"] == 0.01 and v.loc[0, "wait_over_1h_rate"] == 0.02


def test_online_features_match_the_training_frame_and_skew_is_caught() -> None:
    panel = synthetic_panel()
    zones = pd.DataFrame({"LocationID": range(1, 7), "Borough": ["Manhattan", "Queens"] * 3})
    batch = build_features(panel, zones, (1, 6, 24))
    batch = batch[batch["origin"] >= pd.Timestamp("2023-02-15")].sample(400, random_state=0)
    online = dq.online_features(panel, batch)
    report = dq.skew_report(batch, online)
    assert report["compared"].eq(400).all()
    assert report["mismatches"].sum() == 0, report
    drifted = batch.assign(y_roll24=batch["y_roll24"] * 1.01)  # e.g. a changed window in serving
    assert (
        dq.skew_report(drifted, online).set_index("feature")["mismatches"].to_dict()["y_roll24"] > 0
    )


def test_online_features_stay_aligned_when_a_zone_never_has_a_wait() -> None:
    """Phase 10 (real data): zones with trips but no recorded wait vanished from the wait matrix,
    shifting every later zone's wait onto its neighbour and crashing at the last zone."""
    panel = synthetic_panel()
    panel.loc[panel["zone"] == 2, "wait_p50"] = np.nan  # zone 2: trips, never a wait
    zones = pd.DataFrame({"LocationID": range(1, 7), "Borough": ["Manhattan", "Queens"] * 3})
    batch = build_features(panel, zones, (1, 6, 24))
    batch = batch[batch["origin"] >= pd.Timestamp("2023-02-15")].sample(400, random_state=1)
    report = dq.skew_report(batch, dq.online_features(panel, batch))
    assert report["mismatches"].sum() == 0, report
