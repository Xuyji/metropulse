"""Warehouse, features and the end-to-end reliability run on synthetic bronze data."""

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from conftest import ACTIVE_ZONES, BAD_WAIT_HOUR, MISSING_HOUR
from metropulse.config import Settings
from metropulse.features import (
    FEATURES,
    WAIT_FEATURES,
    assign_split,
    build_features,
    build_wait_features,
    us_federal_holidays,
    volume_segment,
)
from metropulse.intervals import InvalidIntervalError
from metropulse.reliability import _variants, run, stress_label
from metropulse.warehouse import build, hour_status


@pytest.fixture(scope="module")
def built(synth_settings: Settings) -> dict[str, Any]:
    return build(synth_settings)


def _gold(settings: Settings, table: str) -> pd.DataFrame:
    return pd.read_parquet(settings.paths.data_dir / "gold" / settings.profile / f"{table}.parquet")


def test_rejects_counted_per_reason_and_duplicates_kept(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    m = built["monthly"][0]
    assert m["rej_invalid_pickup_zone"] == 1
    assert m["rej_pickup_outside_file_month"] == 1
    assert m["dropoff_before_pickup"] == 1  # flagged, still counted (DST fall-back trips)
    assert built["rejected_rows"] == 2
    panel = _gold(synth_settings, "panel")
    dup_hour = panel[(panel["zone"] == 2) & (panel["hour"] == datetime(2024, 11, 7, 10))]
    wait_rows = _gold(synth_settings, "wait_sample")
    assert (
        len(
            wait_rows[
                (wait_rows["zone"] == 2)
                & (wait_rows["request_datetime"] == datetime(2024, 11, 7, 10))
            ]
        )
        == 2
    )
    assert dup_hour["trips"].iloc[0] >= 2


def test_missing_hour_is_null_not_zero_and_dst_labeled(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    panel = _gold(synth_settings, "panel")
    miss = panel[panel["hour"] == MISSING_HOUR]
    assert (miss["status"] == "no_data").all() and miss["trips"].isna().all()
    quiet = panel[(panel["zone"] == 200) & (panel["status"] == "ok")]
    assert (quiet["trips"] == 0).all()  # genuine zero in an hour that has data elsewhere
    dst = panel[panel["hour"] == datetime(2024, 11, 3, 1)]
    assert (dst["status"] == "dst_overlap").all() and dst["trips"].isna().all()
    assert len(panel) == 263 * 30 * 24


def test_hour_status_spring_gap_and_fall_overlap() -> None:
    spring = dict(hour_status(datetime(2025, 3, 9, 0), datetime(2025, 3, 9, 5)))
    assert spring[datetime(2025, 3, 9, 2)] == "dst_gap"
    assert spring[datetime(2025, 3, 9, 3)] == "ok"
    fall = dict(hour_status(datetime(2024, 11, 3, 0), datetime(2024, 11, 3, 3)))
    assert fall[datetime(2024, 11, 3, 1)] == "dst_overlap"
    assert fall[datetime(2024, 11, 3, 2)] == "ok"


def test_federal_holidays_with_observed_days() -> None:
    h = us_federal_holidays(2024)
    assert {date(2024, 11, 28), date(2024, 1, 15), date(2024, 5, 27), date(2024, 12, 25)} <= h
    assert date(2027, 12, 24) in us_federal_holidays(2027)  # Christmas 2027 is a Saturday
    assert date(2023, 1, 2) in us_federal_holidays(2023)  # New Year 2023 is a Sunday


def test_features_never_see_the_future(built: dict[str, Any], synth_settings: Settings) -> None:
    panel = _gold(synth_settings, "panel")
    zones = _gold(synth_settings, "zones")
    full = build_features(panel, zones, (1, 24))
    origin = pd.Timestamp("2024-11-18 12:00")
    tampered = panel.copy()
    future = tampered["hour"] > origin
    tampered.loc[future, ["trips", "wait_p50"]] = 9999.0
    cut = build_features(tampered, zones, (1, 24))
    numeric = [f for f in FEATURES if f not in ("zone", "borough", "horizon")]
    a = full[full["origin"] == origin].set_index(["zone", "horizon"])[numeric]
    b = cut[cut["origin"] == origin].set_index(["zone", "horizon"])[numeric]
    pd.testing.assert_frame_equal(a, b)
    # ...and the target does change, so the tamper reached the future.
    t_full = full[full["origin"] == origin]["target"].to_numpy()
    t_cut = cut[cut["origin"] == origin]["target"].to_numpy()
    assert not np.allclose(np.nan_to_num(t_full), np.nan_to_num(t_cut))


def test_lags_align_with_target_and_missing_stays_nan(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    panel = _gold(synth_settings, "panel")
    f = build_features(panel, _gold(synth_settings, "zones"), (24,))
    row = f[(f["zone"] == 3) & (f["origin"] == pd.Timestamp("2024-11-18 12:00"))].iloc[0]
    trips = panel.set_index(["zone", "hour"])["trips"]
    assert row["target"] == trips[(3, pd.Timestamp("2024-11-19 12:00"))]
    assert row["y_same_hour_last_week"] == trips[(3, pd.Timestamp("2024-11-12 12:00"))]
    after_gap = f[(f["origin"] == MISSING_HOUR) & (f["zone"] == 1)].iloc[0]
    assert np.isnan(after_gap["y_origin"]) and after_gap["missing_share24"] > 0


def test_splits_are_chronological_and_segments_use_train_only(synth_settings: Settings) -> None:
    d = pd.Series([date(2024, 11, 15), date(2024, 11, 16), date(2024, 11, 22), date(2024, 11, 23)])
    assert assign_split(d, synth_settings.model).tolist() == ["train", "calib", "calib", "test"]
    df = pd.DataFrame({"zone": [1, 1, 2, 2], "target": [0.5, 1000.0, 20.0, 0.0],
                       "split": ["train", "test", "train", "test"]})  # fmt: skip
    assert volume_segment(df).tolist() == ["under_1_per_h"] * 2 + ["10_50_per_h"] * 2


def test_end_to_end_reliability_run(built: dict[str, Any], synth_settings: Settings) -> None:
    summary = run(synth_settings)
    out = synth_settings.paths.reports_dir / "generated" / "actual" / "small" / "reliability"
    for name in ("summary.json", "observability.md", "demand_slices.csv", "demand_weekly.csv",
                 "demand_alerts.csv", "demand_anomalies.csv", "wait_slices.csv"):  # fmt: skip
        assert (out / name).exists(), name
    d = summary["demand"]
    assert set(d["rows"]) == {"train", "calib", "test"} and min(d["rows"].values()) > 0
    slices = pd.read_csv(out / "demand_slices.csv")
    overall = slices[slices["slice_by"] == "all"].set_index("variant")
    assert set(overall.index) == {"uncalibrated", "cqr_global", "cqr_by_horizon_segment"}
    assert overall["coverage"].between(0, 1).all()
    assert "thanksgiving" in set(slices.loc[slices["slice_by"] == "stress", "slice"])
    assert set(slices.loc[slices["slice_by"] == "zone", "slice"].astype(int)) >= set(ACTIVE_ZONES)
    report = (out / "observability.md").read_text(encoding="utf-8")
    assert "Provenance: actual" in report and summary["version"]["model_version"] in report


def test_wait_stats_exclude_pickup_before_request(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    assert built["monthly"][0]["pickup_before_request"] == 1
    panel = _gold(synth_settings, "panel")
    cell = panel[(panel["zone"] == 3) & (panel["hour"] == BAD_WAIT_HOUR)].iloc[0]
    assert cell["wait_n"] == cell["trips"] - 1  # counted as a trip, not as a wait
    waits = _gold(synth_settings, "wait_sample")
    assert (waits["wait_s"] >= 0).all() and (waits["wait_s"] <= 3600).all()


def test_wait_features_never_see_the_request_hour(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    panel, zones = _gold(synth_settings, "panel"), _gold(synth_settings, "zones")
    waits = _gold(synth_settings, "wait_sample")
    request_hour = pd.Timestamp("2024-11-18 12:00")
    rows = waits[waits["request_datetime"].dt.floor("h") == request_hour]
    assert len(rows) > 0
    tampered = panel.copy()
    tampered.loc[tampered["hour"] >= request_hour, ["trips", "wait_p50"]] = 9999.0
    numeric = [f for f in WAIT_FEATURES if f not in ("zone", "borough", "license")]
    a = build_wait_features(panel, zones, rows)[numeric]
    b = build_wait_features(tampered, zones, rows)[numeric]
    pd.testing.assert_frame_equal(a, b)
    assert (a["y_origin"] < 9999).all()


def test_holiday_flag_follows_the_target_hour(
    built: dict[str, Any], synth_settings: Settings
) -> None:
    f = build_features(_gold(synth_settings, "panel"), _gold(synth_settings, "zones"), (24,))
    z1 = f[f["zone"] == 1].set_index("origin")
    assert z1.loc[pd.Timestamp("2024-11-27 12:00"), "target_holiday"] == 1  # target: Thanksgiving
    assert z1.loc[pd.Timestamp("2024-11-28 12:00"), "target_holiday"] == 0  # origin on Thanksgiving


def test_stress_period_includes_its_last_day(synth_settings: Settings) -> None:
    ts = pd.Series(pd.to_datetime(["2024-11-26 23:00", "2024-11-27 00:00", "2024-11-30 23:00",
                                   "2024-12-01 00:00"]))  # fmt: skip
    assert stress_label(ts, synth_settings).tolist() == [
        "normal",
        "thanksgiving",
        "thanksgiving",
        "normal",
    ]


def test_uncalibrated_intervals_are_floored_at_zero() -> None:
    q = np.tile([[-3.0, 1.0, 4.0], [-1.0, 0.5, 2.0]], (10, 1))  # 20 calibration rows
    g = pd.Series(["a"] * 20)
    variants, _ = _variants(q, q, np.tile([0.0, 1.0], 10), 0.2, g, g)
    assert all((v >= 0).all() for v in variants.values())


def test_calibration_set_too_small_is_an_error_not_infinite_intervals() -> None:
    q = np.array([[0.0, 1.0, 2.0]] * 2)
    g = pd.Series(["a", "a"])
    with pytest.raises(InvalidIntervalError):
        _variants(q, q, np.array([0.0, 1.0]), 0.2, g, g)
