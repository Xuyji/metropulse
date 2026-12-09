"""Point-in-time guarantees of the Phase 2 external features (ADR-0014)."""

from __future__ import annotations

import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metropulse import external as ex

HOURS = pd.date_range("2025-01-01", "2025-03-31 23:00", freq="h")


def _tables(rng: np.random.Generator, hours: pd.DatetimeIndex = HOURS) -> dict[str, pd.DataFrame]:
    HOURS = hours
    n = len(HOURS)
    obs = pd.DataFrame({"hour": HOURS, "temp": rng.normal(5, 5, n), "precip": rng.exponential(0.2, n),
                        "wind": rng.normal(4, 1, n), "visibility": rng.normal(15, 2, n),
                        "snow_depth": rng.exponential(1, n)})  # fmt: skip
    obs["available_at"] = obs["hour"] + ex.OBS_DELAY
    fc = pd.DataFrame({"hour": HOURS, **{v: rng.normal(size=n) for v in ex.FCST_VARS}})
    fc["available_at"] = fc["hour"] - ex.FCST_LEAD
    crz = pd.DataFrame({"hour": HOURS, "entries": rng.poisson(5000, n).astype(float)})
    crz["available_at"] = crz["hour"] + ex.OBS_DELAY
    posted = pd.Series(
        HOURS[0] + pd.to_timedelta(np.sort(rng.uniform(0, n * 60, 3000)), unit="min")
    )
    transit = pd.DataFrame({"event_id": range(3000), "agency": rng.choice(["NYCT Subway", "BT"], 3000),
                            "posted": posted, "status_label": "delays", "severe": rng.integers(0, 2, 3000),
                            "available_at": posted})  # fmt: skip
    starts = pd.Series(HOURS[24::50][:40]) + pd.Timedelta(minutes=10)
    sports = pd.DataFrame({"event_id": range(len(starts)), "start": starts, "zone": rng.choice([1, 2], len(starts)),
                           "venue": "x", "league": "nba", "status": "STATUS_FINAL",
                           "available_at": starts - ex.SCHEDULE_LEAD})  # fmt: skip
    air = pd.DataFrame([(a, h, int(rng.integers(0, 40))) for a in ex.AIRPORT_ZONES for h in HOURS],
                       columns=["airport", "hour", "flights"])  # fmt: skip
    air["available_at"] = air["hour"] - ex.SCHEDULE_LEAD
    ev_start = pd.Series(HOURS[30::70][:30])
    events = pd.DataFrame({"event_id": range(len(ev_start)), "start": ev_start, "end": ev_start + pd.Timedelta(hours=5),
                           "event_type": "Parade", "event_borough": rng.choice(["Manhattan", "Queens"], len(ev_start)),
                           "available_at": ev_start - ex.EVENT_LEAD})  # fmt: skip
    return {"weather_obs": obs, "weather_fcst": fc, "congestion": crz, "transit": transit,
            "sports": sports, "airport": air, "permitted_events": events}  # fmt: skip


def _rows(origin: pd.Timestamp) -> pd.DataFrame:
    zones = [1, 2, 132, 138]
    r = pd.DataFrame(
        [(origin, z, h) for z in zones for h in (1, 6, 24)], columns=["origin", "zone", "horizon"]
    )
    r["target_time"] = r["origin"] + pd.to_timedelta(r["horizon"], unit="h")
    return r


BOROUGHS = {1: "Manhattan", 2: "Queens", 132: "Queens", 138: "Queens"}


def _scramble_after(tables: dict[str, pd.DataFrame], cut: pd.Timestamp, rng: np.random.Generator) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Replace every value that was not yet available at `cut` (and move unseen events)."""
    out = {}
    for name, t in tables.items():
        t = t.copy()
        late = t["available_at"] > cut
        for c in t.columns:
            if c in ("hour", "available_at") or not pd.api.types.is_numeric_dtype(t[c]):
                continue
            t.loc[late, c] = rng.permutation(t.loc[late, c].to_numpy())
        if name == "transit":  # alerts posted after the cut: new ones appear at random times
            t.loc[late, ["posted", "available_at"]] = cut + pd.Timedelta(minutes=1)
        out[name] = t
    return out


@pytest.mark.parametrize("group", list(ex.GROUPS))
def test_no_feature_changes_when_unavailable_data_changes(group: str) -> None:
    rng = np.random.default_rng(0)
    tables = _tables(rng)
    origin = pd.Timestamp("2025-02-14 17:00")
    rows = _rows(origin)
    before = ex.build_group(group, rows, tables, BOROUGHS)
    after = ex.build_group(group, rows, _scramble_after(tables, origin, rng), BOROUGHS)
    pd.testing.assert_frame_equal(before, after)
    assert before.notna().any().all(), "every column should have data inside the synthetic period"


def test_weather_obs_uses_only_reported_hours() -> None:
    tables = _tables(np.random.default_rng(1))
    origin = pd.Timestamp("2025-02-14 17:00")
    f = ex.build_group("weather_obs", _rows(origin), tables, BOROUGHS)
    obs = tables["weather_obs"].set_index("hour")
    assert np.allclose(
        f["wx_temp_obs"], float(obs["temp"][origin - ex.OBS_DELAY])
    )  # 15:00 bucket, not 16:00


def test_latest_returns_nan_after_a_source_outage() -> None:
    v = pd.DataFrame(
        {"available_at": pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00"]), "x": [1.0, 2.0]}
    )
    at = pd.Series(
        pd.to_datetime(
            ["2025-01-01 00:30", "2025-01-01 03:00", "2025-01-01 09:00", "2024-12-31 00:00"]
        )
    )
    got = ex.latest(v, at, ["x"], timedelta(hours=6))["x"].to_numpy()
    assert got[0] == 1 and got[1] == 2 and np.isnan(got[2]) and np.isnan(got[3])


def test_forecasts_are_masked_when_issued_after_the_origin() -> None:
    v = pd.DataFrame({"hour": pd.to_datetime(["2025-01-03 00:00"]), "x": [7.0]})
    v["available_at"] = v["hour"] - ex.FCST_LEAD
    target = pd.Series(pd.to_datetime(["2025-01-03 00:00", "2025-01-03 00:00"]))
    origin = pd.Series(
        pd.to_datetime(["2025-01-02 00:00", "2025-01-01 05:00"])
    )  # 24 h and 43 h ahead
    got = ex.at_hour(v, target, origin, ["x"])["x"].to_numpy()
    assert got[0] == 7 and np.isnan(got[1])


def test_alert_counts_window_and_archive_end() -> None:
    times = pd.Series(pd.to_datetime(["2025-01-01 10:00", "2025-01-01 10:30", "2025-01-01 12:59"]))
    at = pd.Series(pd.to_datetime(["2025-01-01 11:00", "2025-01-01 13:00", "2025-01-01 13:30"]))
    assert ex.count_between(times, at, timedelta(hours=1)).tolist() == [1, 1, 1]
    assert ex.count_between(times, at, timedelta(hours=3)).tolist() == [2, 2, 1]
    t = pd.DataFrame({"agency": "NYCT Subway", "severe": 0, "available_at": times, "posted": times})
    rows = pd.DataFrame(
        {"origin": pd.to_datetime(["2025-01-01 13:00", "2025-01-02 12:00"]), "zone": 1}
    )
    rows["target_time"] = rows["origin"] + pd.Timedelta(hours=1)
    f = ex.build_group("transit", rows, {"transit": t}, BOROUGHS)
    assert f["subway_alerts_3h"].isna().tolist() == [
        False,
        True,
    ]  # beyond the archive: unknown, not 0


def test_observances_known_dates() -> None:
    days = pd.Series(pd.to_datetime(["2025-11-28", "2025-04-20", "2025-11-02", "2025-06-29",
                                     "2025-03-17", "2025-12-24", "2025-07-03", "2025-07-08"]))  # fmt: skip
    f = ex.observances(days)
    assert f["observance"].tolist()[:6] == [1, 4, 6, 7, 8, 2]
    assert f["days_to_holiday"].iloc[6] == 1 and f["days_since_holiday"].iloc[7] == 4
    assert ex._easter(2026) == date(2026, 4, 5)


def test_point_zone_ray_casting() -> None:
    square = [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]
    geo = {
        "features": [
            {
                "properties": {"LocationID": 7},
                "geometry": {"type": "Polygon", "coordinates": square},
            }
        ]
    }
    assert ex.point_zone(geo, 0.5, 0.5) == 7
    assert ex.point_zone(geo, 1.5, 0.5) is None


def test_sports_counts_by_zone_and_city() -> None:
    start = pd.Timestamp("2025-01-10 19:00")
    g = pd.DataFrame({"event_id": [1], "start": [start], "zone": [2], "venue": ["x"], "league": ["nba"],
                      "status": ["STATUS_FINAL"], "available_at": [start - ex.SCHEDULE_LEAD]})  # fmt: skip
    rows = pd.DataFrame({"origin": [start - pd.Timedelta(hours=6)] * 3, "zone": [2, 2, 1],
                         "target_time": [start - pd.Timedelta(hours=1), start + pd.Timedelta(hours=3), start]})  # fmt: skip
    f = ex.build_group("sports", rows, {"sports": g}, BOROUGHS)
    assert f["game_zone_pre"].tolist() == [1, 0, 0]
    assert f["game_zone_post"].tolist() == [0, 1, 0]
    assert f["games_city"].tolist() == [1, 1, 1]


def test_add_external_missing_source_is_nan() -> None:
    rows = _rows(pd.Timestamp("2025-02-14 17:00"))
    out = ex.add_external(rows, {}, BOROUGHS, ["transit", "calendar_ext"])
    assert out[ex.GROUPS["transit"]].isna().all().all()
    assert out["observance"].notna().all()


# ---------------------------------------------------------------- download parsers (offline)


def test_rain_uses_the_hourly_maximum_of_accumulating_reports(tmp_path: Path) -> None:
    lines = ["DATE|temperature|precipitation|wind_speed|visibility|snow_depth"]
    for minute, mm in (
        ("23", 0.0),
        ("29", 6.0),
        ("36", 19.3),
        ("46", 28.1),
        ("51", 29.5),
        ("58", 0.5),
    ):
        lines.append(f"2024-07-18T01:{minute}:00|25|{mm}|2|16|")
    for s in ex.STATIONS:
        p = tmp_path / "ghcnh" / f"{s}_2024.psv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines), encoding="utf-8")
    m: list[dict[str, object]] = []
    w = ex.fetch_weather_obs(tmp_path, [2024], m)
    assert w["hour"].tolist() == [pd.Timestamp("2024-07-17 21:00")]  # 01 UTC = 21 New York (EDT)
    assert w["precip"].iloc[0] == pytest.approx(29.5)  # not the 83.4 a sum would give
    assert len(m) == 3


def test_flight_times_of_2400_and_overnight_arrivals(tmp_path: Path) -> None:
    csv = (
        "FlightDate,Origin,Dest,CRSDepTime,CRSArrTime\n"
        "2025-01-01,JFK,LAX,2400,0300\n"  # midnight departure: next day 00:00
        "2025-01-01,ORD,LGA,2300,0030\n"  # lands after midnight: next day 00:00
        "2025-01-01,BOS,JFK,2200,2400\n"  # lands at 2400: next day 00:00
        "2025-01-01,JFK,MIA,0815,1130\n"
        "2025-01-31,ORD,JFK,2300,0130\n"
    )  # fmt: skip  (lands 1 Feb: not fetched)
    p = tmp_path / "bts" / "2025-01.zip"
    p.parent.mkdir(parents=True)
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("On_Time.csv", csv)
    a = ex.fetch_airport(tmp_path, ["2025-01"], [])
    got = a[a["flights"] > 0].groupby(["airport", "hour"])["flights"].sum()
    midnight = pd.Timestamp("2025-01-02 00:00")
    assert got[("JFK", midnight)] == 2 and got[("LGA", midnight)] == 1
    assert got[("JFK", pd.Timestamp("2025-01-01 08:00"))] == 1
    assert (
        a.loc[a["hour"] == pd.Timestamp("2025-01-01 03:00"), "flights"].sum() == 0
    )  # real zero, not missing
    assert a["hour"].max() == pd.Timestamp("2025-01-31 23:00")  # February: absent, not false zeros
    assert len(a) == 2 * 31 * 24


def test_events_without_a_usable_end_get_one_hour(tmp_path: Path) -> None:
    rows = [{"event_id": "1", "start_date_time": "2025-03-01T10:00:00.000", "event_type": "Parade",
             "event_borough": "Manhattan", "street_closure_type": "Full Street Closure"},
            {"event_id": "2", "start_date_time": "2025-03-01T12:00:00.000", "end_date_time": "2025-03-01T11:00:00.000",
             "event_type": "Street Event", "event_borough": "Queens", "street_closure_type": "Full Street Closure"},
            {"event_id": "3", "start_date_time": "2025-03-01T09:00:00.000", "end_date_time": "2025-03-01T15:00:00.000",
             "event_type": "Street Event", "event_borough": "Queens", "street_closure_type": "Full Street Closure"}]  # fmt: skip
    for i, page in (("bkfu-528j", rows), ("tvpp-9vvx", [])):
        p = tmp_path / "events" / f"{i}_00000000.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(page), encoding="utf-8")
    e = ex.fetch_events(tmp_path, date(2025, 1, 1), [])
    assert e.set_index("event_id")["end_imputed"].to_dict() == {"1": True, "2": True, "3": False}
    assert (e.set_index("event_id")["end"]["1"]) == pd.Timestamp("2025-03-01 11:00")
    rows_ = pd.DataFrame({"origin": [pd.Timestamp("2025-03-01 09:00")] * 2, "zone": [1, 2],
                          "target_time": [pd.Timestamp("2025-03-01 10:00")] * 2})  # fmt: skip
    f = ex.build_group("permitted_events", rows_, {"permitted_events": e}, BOROUGHS)
    assert f["street_events_borough"].tolist() == [1, 1] and f["street_events_city"].tolist() == [
        2,
        2,
    ]
