"""Phase 2 external data (ADR-0014).

Each source is downloaded once into data/bronze/external/raw/, then normalised to a tidy table
(data/bronze/external/<table>.parquet). Every row carries `available_at`, the earliest time the
value could have been known, in New York local time like the trip panel. Feature builders admit
a value into a forecast row (origin o, target o + h) only if available_at <= o, the start of the
origin hour, which is earlier than the forecast is actually made.

    metropulse --profile extended phase2 --stage fetch
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.config import Settings
from metropulse.features import us_federal_holidays
from metropulse.ingest import sha256
from metropulse.ops import log, write_json
from metropulse.sources import month_range

TZ = "America/New_York"
HEADERS = {"User-Agent": "metropulse-research/0.2 (public-data research project)"}
GHCNH = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/{y}/psv/GHCNh_{s}_{y}.psv"
STATIONS = ["USW00094728", "USW00014732", "USW00094789"]  # Central Park, LaGuardia, JFK
OPEN_METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"
FCST_VARS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]
FCST_LEAD = timedelta(hours=42)  # day-2 run for hour t: issued 48 h before t, published within 6 h
OBS_DELAY = timedelta(hours=2)  # hour bucket [t, t+1h) is reported by t + 1h; one more for safety
SODA_NY = "https://data.ny.gov/resource/{id}.json"
SODA_NYC = "https://data.cityofnewyork.us/resource/{id}.json"
TOLL_START = pd.Timestamp("2025-01-05")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team}/schedule"
TEAMS = [("baseball/mlb", "nyy"), ("baseball/mlb", "nym"), ("basketball/nba", "ny"),
         ("basketball/nba", "bkn"), ("hockey/nhl", "nyr"), ("hockey/nhl", "nyi"),
         ("football/nfl", "nyg"), ("football/nfl", "nyj")]  # fmt: skip
# Published venue coordinates (lon, lat); the zone is looked up in the taxi-zone polygons.
VENUES = {"Yankee Stadium": (-73.9262, 40.8296), "Citi Field": (-73.8458, 40.7571),
          "Madison Square Garden": (-73.9934, 40.7505), "Barclays Center": (-73.9754, 40.6826),
          "UBS Arena": (-73.7255, 40.7117), "MetLife Stadium": (-74.0745, 40.8135)}  # fmt: skip
SCHEDULE_LEAD = timedelta(
    days=30
)  # season schedules are published months ahead; 30 d is conservative
BTS = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
AIRPORT_ZONES = {"JFK": 132, "LGA": 138}
EVENT_LEAD = timedelta(days=7)  # ADR-0014: permits have no issue date; assume known 7 days ahead
STREET_CLOSING = ("Full Street Closure", "Sidewalk and Street Closure")
SEVERE = ("suspended", "part-suspended", "severe-delays")

GROUPS: dict[str, list[str]] = {
    "weather_obs": ["wx_temp_obs", "wx_precip_obs", "wx_precip_obs_3h", "wx_wind_obs",
                    "wx_visibility_obs", "wx_snow_depth_obs"],
    "weather_fcst": ["fc_temp", "fc_precip", "fc_snowfall", "fc_wind"],
    "calendar_ext": ["observance", "days_to_holiday", "days_since_holiday"],
    "sports": ["game_zone_pre", "game_zone_post", "games_city"],
    "transit": ["subway_alerts_1h", "subway_alerts_3h", "subway_severe_3h", "bt_alerts_3h"],
    "congestion": ["toll_active", "crz_entries_last", "crz_entries_last_week"],
    "airport": ["flights_zone", "flights_city"],
    "permitted_events": ["street_events_borough", "street_events_city"],
}  # fmt: skip
ORACLE = [
    "wx_temp_target",
    "wx_precip_target",
    "wx_snow_depth_target",
]  # diagnostic, never eligible
UNAVAILABLE = {
    "concerts": "no free source lists historical concerts with timestamps",
    "road_closures": "NYC DOT closure datasets hold current closures only (no history before the "
    "snapshot); the permit dataset was not usable from the API",
}


def ext_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "bronze" / "external"
    (d / "raw").mkdir(parents=True, exist_ok=True)
    return d


def _local(ts: pd.Series, utc: bool) -> pd.Series:
    t = pd.to_datetime(ts, utc=utc)
    return t.dt.tz_convert(TZ).dt.tz_localize(None) if utc else t


# ---------------------------------------------------------------- download


def http_get(url: str, *, retries: int = 5, timeout: int = 120) -> bytes:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADERS), timeout=timeout
            ) as r:
                return bytes(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == retries:
                raise
        except OSError:
            if attempt == retries:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def cached(raw: Path, name: str, url: str, manifest: list[dict[str, Any]]) -> Path:
    """Download once; later runs reuse the file. Records url, bytes, hash and fetch time."""
    path = raw / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(http_get(url))
        tmp.replace(path)
    manifest.append({"file": name, "url": url, "bytes": path.stat().st_size, "sha256": sha256(path),
                     "fetched_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()})  # fmt: skip
    return path


def soda_pages(base: str, query: dict[str, str], raw: Path, stem: str, manifest: list[dict[str, Any]],
               page: int = 50_000) -> pd.DataFrame:  # fmt: skip
    """All rows of a Socrata query, page by page (query must have a deterministic $order)."""
    frames, offset = [], 0
    while True:
        url = (
            base
            + "?"
            + urllib.parse.urlencode({**query, "$limit": str(page), "$offset": str(offset)})
        )
        rows = json.loads(
            cached(raw, f"{stem}_{offset:08d}.json", url, manifest).read_text("utf-8")
        )
        frames.append(pd.DataFrame(rows))
        if len(rows) < page:
            return pd.concat(frames, ignore_index=True)
        offset += page


def fetch_weather_obs(raw: Path, years: list[int], m: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["DATE", "temperature", "precipitation", "wind_speed", "visibility", "snow_depth"]
    frames = []
    for s in STATIONS:
        for y in years:
            p = cached(raw, f"ghcnh/{s}_{y}.psv", GHCNH.format(s=s, y=y), m)
            d = pd.read_csv(p, sep="|", usecols=cols, low_memory=False)
            d["station"] = s
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["hour"] = _local(d["DATE"], utc=True).dt.floor("h")
    # Special reports carry the accumulation since the last routine one, so the max, not the sum.
    per_station = d.groupby(["station", "hour"]).agg(
        temp=("temperature", "mean"), precip=("precipitation", "max"), wind=("wind_speed", "mean"),
        visibility=("visibility", "mean"), snow_depth=("snow_depth", "max"))  # fmt: skip
    out = per_station.groupby("hour").mean().reset_index()  # mean over the three stations
    out["available_at"] = out["hour"] + OBS_DELAY
    return out


def fetch_weather_fcst(raw: Path, start: date, end: date, m: list[dict[str, Any]]) -> pd.DataFrame:
    q = {"latitude": "40.7789", "longitude": "-73.9692", "timezone": TZ, "start_date": start.isoformat(),
         "end_date": end.isoformat(), "hourly": ",".join(f"{v}_previous_day2" for v in FCST_VARS)}  # fmt: skip
    p = cached(
        raw, f"open_meteo_{start}_{end}.json", OPEN_METEO + "?" + urllib.parse.urlencode(q), m
    )
    h = json.loads(p.read_text("utf-8"))["hourly"]
    out = pd.DataFrame({"hour": pd.to_datetime(h["time"]),
                        **{v: pd.to_numeric(pd.Series(h[f"{v}_previous_day2"]), errors="coerce") for v in FCST_VARS}})  # fmt: skip
    out = out.drop_duplicates("hour")  # the repeated wall-clock hour when clocks fall back
    out["available_at"] = out["hour"] - FCST_LEAD
    return out


def point_zone(geo: dict[str, Any], lon: float, lat: float) -> int | None:
    """Taxi zone containing a point (ray casting on the outer rings), or None outside the city."""
    for feat in geo["features"]:
        g = feat["geometry"]
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            ring = np.asarray(poly[0], float)
            x, y = ring[:, 0], ring[:, 1]
            x2, y2 = np.roll(x, -1), np.roll(y, -1)
            cross = (y > lat) != (y2 > lat)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = x + (lat - y) * (x2 - x) / (y2 - y)
            if np.count_nonzero(cross & (lon < xi)) % 2:
                return int(feat["properties"]["LocationID"])
    return None


def fetch_sports(
    raw: Path, seasons: list[int], geo: dict[str, Any], m: list[dict[str, Any]]
) -> pd.DataFrame:
    rows = []
    for path, team in TEAMS:
        for season in seasons:
            for stype in (2, 3):  # regular season, postseason
                url = ESPN.format(path=path, team=team) + f"?season={season}&seasontype={stype}"
                try:
                    p = cached(
                        raw, f"espn/{path.replace('/', '_')}_{team}_{season}_{stype}.json", url, m
                    )
                except urllib.error.HTTPError:
                    continue
                for e in json.loads(p.read_text("utf-8")).get("events", []):
                    c = e["competitions"][0]
                    home = next((x for x in c["competitors"] if x["homeAway"] == "home"), None)
                    venue = c.get("venue", {}).get("fullName", "")
                    rows.append({"event_id": e["id"], "start_utc": e["date"], "league": path.split("/")[1],
                                 "home": (home or {}).get("team", {}).get("abbreviation", ""), "team": team,
                                 "venue": venue, "status": c["status"]["type"]["name"]})  # fmt: skip
    d = pd.DataFrame(rows).drop_duplicates("event_id")
    d = d[d["venue"].isin(VENUES)].copy()  # home games at the NYC-area venues (no neutral sites)
    d["start"] = _local(d["start_utc"], utc=True)
    d["zone"] = d["venue"].map({v: point_zone(geo, *xy) for v, xy in VENUES.items()})
    d["available_at"] = d["start"] - SCHEDULE_LEAD
    return d.drop(columns="start_utc").reset_index(drop=True)


def fetch_transit(raw: Path, start: date, m: list[dict[str, Any]]) -> pd.DataFrame:
    q = {"$select": "alert_id,event_id,update_number,date,agency,status_label",
         "$where": f"date >= '{start}T00:00:00' AND agency in ('NYCT Subway', 'BT')", "$order": "alert_id"}  # fmt: skip
    d = soda_pages(SODA_NY.format(id="7kct-peq7"), q, raw / "mta_alerts", "page", m)
    d = d[d["update_number"].astype(int) == 0].copy()  # first posting of each incident
    d["posted"] = pd.to_datetime(d["date"])  # floating timestamps: New York local time
    d["available_at"] = d["posted"]
    d["severe"] = d["status_label"].fillna("").str.contains("|".join(SEVERE)).astype(int)
    return d[["event_id", "agency", "posted", "status_label", "severe", "available_at"]]


def fetch_congestion(raw: Path, m: list[dict[str, Any]]) -> pd.DataFrame:
    q = {
        "$select": "toll_hour, sum(crz_entries) AS entries",
        "$group": "toll_hour",
        "$order": "toll_hour",
    }
    d = soda_pages(SODA_NY.format(id="t6yz-b64h"), q, raw / "crz", "hourly", m)
    d = pd.DataFrame(
        {"hour": pd.to_datetime(d["toll_hour"]), "entries": pd.to_numeric(d["entries"])}
    )
    d = d.groupby("hour")["entries"].sum().reset_index()  # fall-back hour appears twice
    d["available_at"] = d["hour"] + OBS_DELAY
    return d


def fetch_airport(raw: Path, months: list[str], m: list[dict[str, Any]]) -> pd.DataFrame:
    use = ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime"]
    frames, fetched = [], []
    for month in months:
        y, mo = int(month[:4]), int(month[5:])
        try:
            p = cached(raw, f"bts/{month}.zip", BTS.format(y=y, m=mo), m)
        except urllib.error.HTTPError:
            log("phase2.fetch.missing", source="bts", month=month)
            continue
        fetched.append(month)
        with zipfile.ZipFile(p) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            d = pd.read_csv(
                io.BytesIO(z.read(name)),
                usecols=use,
                dtype={"CRSDepTime": "Int64", "CRSArrTime": "Int64"},
            )
        day = pd.to_datetime(d["FlightDate"])
        for side, col, other in (
            ("Origin", "CRSDepTime", None),
            ("Dest", "CRSArrTime", "CRSDepTime"),
        ):
            sel = d[side].isin(AIRPORT_ZONES)
            t = d.loc[sel, col].astype(float)
            when = day[sel] + pd.to_timedelta(t // 100, unit="h")  # 2400 = midnight = next day
            if other:  # arrival earlier on the clock than departure: it lands the next day
                when += pd.to_timedelta((t < d.loc[sel, other].astype(float)).astype(int), unit="D")
            frames.append(
                pd.DataFrame({"airport": d.loc[sel, side].to_numpy(), "hour": when.to_numpy()})
            )
    f = pd.concat(frames, ignore_index=True)
    counts = f.groupby(["airport", "hour"]).size()
    # Zero-flight hours are real zeros inside the months fetched. A month not fetched stays absent
    # (NaN downstream), even if overnight arrivals from the month before spill into its first day.
    covered = pd.DatetimeIndex(
        [
            h
            for mo in fetched
            for h in pd.date_range(mo + "-01", periods=pd.Period(mo).days_in_month * 24, freq="h")
        ]
    )
    full = pd.MultiIndex.from_product([sorted(AIRPORT_ZONES), covered], names=["airport", "hour"])
    out = counts.reindex(full, fill_value=0).rename("flights").reset_index()
    out["available_at"] = out["hour"] - SCHEDULE_LEAD  # caveat in ADR-0014: near point-in-time
    return out


def fetch_events(raw: Path, start: date, m: list[dict[str, Any]]) -> pd.DataFrame:
    closing = ", ".join(f"'{c}'" for c in STREET_CLOSING)
    q = {"$select": "event_id,start_date_time,end_date_time,event_type,event_borough,street_closure_type",
         "$where": f"start_date_time >= '{start}T00:00:00' AND street_closure_type in ({closing})",
         "$order": "event_id"}  # fmt: skip
    frames = [
        soda_pages(SODA_NYC.format(id=i), q, raw / "events", i, m)
        for i in ("bkfu-528j", "tvpp-9vvx")
    ]
    d = pd.concat(frames, ignore_index=True).drop_duplicates("event_id")
    d["start"] = pd.to_datetime(d["start_date_time"])
    end = pd.to_datetime(d.get("end_date_time", pd.Series(pd.NaT, index=d.index)))
    d["end_imputed"] = end.isna() | (end < d["start"])  # no or impossible end: assume one hour
    d["end"] = end.where(~d["end_imputed"], d["start"] + timedelta(hours=1))
    d["end"] = d["end"].clip(upper=d["start"] + timedelta(hours=72))
    d["available_at"] = d["start"] - EVENT_LEAD
    return d[
        ["event_id", "start", "end", "end_imputed", "event_type", "event_borough", "available_at"]
    ]


def fetch_all(settings: Settings, geo: dict[str, Any]) -> dict[str, Any]:
    """Download every source (cached), write the tidy tables and a manifest."""
    d = ext_dir(settings)
    raw = d / "raw"
    start = date.fromisoformat(settings.data.start_month + "-01")
    if settings.research is None:
        raise ValueError("profile has no research section")
    end = settings.research.final_end
    jobs: dict[str, Callable[[list[dict[str, Any]]], pd.DataFrame]] = {
        "weather_obs": lambda m: fetch_weather_obs(raw, list(range(start.year, end.year + 1)), m),
        "weather_fcst": lambda m: fetch_weather_fcst(raw, start, end, m),
        "sports": lambda m: fetch_sports(raw, list(range(start.year - 1, end.year + 2)), geo, m),
        "transit": lambda m: fetch_transit(raw, start, m),
        "congestion": lambda m: fetch_congestion(raw, m),
        "airport": lambda m: fetch_airport(raw, month_range(settings.data.start_month, settings.data.end_month), m),
        "permitted_events": lambda m: fetch_events(raw, start, m),
    }  # fmt: skip
    manifest: dict[str, Any] = {"unavailable": UNAVAILABLE, "tables": {}}
    for name, job in jobs.items():
        files: list[dict[str, Any]] = []
        try:
            table = job(files)
        except Exception as e:  # one broken source must not hide the others; it is recorded
            manifest["tables"][name] = {"error": f"{type(e).__name__}: {e}", "files": files}
            log("phase2.fetch.failed", source=name, error=str(e))
            continue
        table.to_parquet(d / f"{name}.parquet")
        t = table["available_at"]
        manifest["tables"][name] = {"rows": len(table), "first": str(t.min()), "last": str(t.max()),
                                    "bytes": sum(f["bytes"] for f in files), "files": len(files),
                                    "sha256": sha256(d / f"{name}.parquet")}  # fmt: skip
        if "end_imputed" in table:
            manifest["tables"][name]["end_imputed"] = int(table["end_imputed"].sum())
        log("phase2.fetch", source=name, rows=len(table))
    write_json(d / "_manifest.json", manifest)
    return manifest


def load_tables(settings: Settings) -> dict[str, pd.DataFrame]:
    d = ext_dir(settings)
    tables = {p.stem: pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))}
    for t in tables.values():  # parquet may round-trip as datetime64[us]; the panel is [ns]
        for c in t.columns[t.dtypes.astype(str).str.startswith("datetime64")]:
            t[c] = t[c].astype("datetime64[ns]")
    return tables


# ---------------------------------------------------------------- point-in-time features


def latest(
    values: pd.DataFrame, at: pd.Series, cols: list[str], max_age: timedelta
) -> pd.DataFrame:
    """For each time in `at`, the newest row with available_at <= that time (NaN if older than
    max_age, so a source outage is missing data, not a stale value)."""
    keys = pd.DataFrame({"t": np.sort(at.unique())}).astype({"t": "datetime64[ns]"})
    v = values.sort_values("available_at")[["available_at", *cols]].astype(
        {"available_at": "datetime64[ns]"}
    )
    j = pd.merge_asof(
        keys, v, left_on="t", right_on="available_at", tolerance=pd.Timedelta(max_age)
    )
    j = j.set_index("t")
    return pd.DataFrame({c: at.map(j[c]).to_numpy() for c in cols}, index=at.index)


def at_hour(
    values: pd.DataFrame, hour: pd.Series, origin: pd.Series, cols: list[str]
) -> pd.DataFrame:
    """Values for a given hour (e.g. the target hour), kept only where available_at <= origin."""
    v = values.drop_duplicates("hour").set_index("hour")
    ok = (hour.map(v["available_at"]) <= origin).to_numpy()
    return pd.DataFrame(
        {c: np.where(ok, hour.map(v[c]).to_numpy(float), np.nan) for c in cols}, index=hour.index
    )


def count_between(times: pd.Series, at: pd.Series, window: timedelta) -> np.ndarray:
    """Number of `times` in (at - window, at]."""
    t = np.sort(times.to_numpy("datetime64[ns]"))
    a = at.to_numpy("datetime64[ns]")
    return np.searchsorted(t, a, "right") - np.searchsorted(t, a - np.timedelta64(window), "right")


def _hourly_counts(starts: pd.Series, ends: pd.Series, keys: pd.Series) -> pd.Series:
    """Count of intervals [start, end] covering each (key, hour)."""
    hours = [
        pd.date_range(s.floor("h"), max(e, s).floor("h"), freq="h")
        for s, e in zip(starts, ends, strict=True)
    ]
    long = pd.DataFrame({"key": np.repeat(keys.to_numpy(), [len(h) for h in hours]),
                         "hour": np.concatenate([h.to_numpy() for h in hours]) if hours else []})  # fmt: skip
    return long.groupby(["key", "hour"]).size()


def observances(days: pd.Series) -> pd.DataFrame:
    """Calendar facts known years ahead: a few NYC observances and distance to federal holidays."""
    uniq = pd.Series(pd.to_datetime(days.unique()))
    years = range(uniq.dt.year.min() - 1, uniq.dt.year.max() + 2)
    fed = np.array(
        sorted(np.datetime64(d) for y in years for d in us_federal_holidays(y)),
        dtype="datetime64[D]",
    )
    named: dict[date, int] = {}
    for y in years:
        nov1 = date(y, 11, 1)
        thanks = nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21)
        named[thanks + timedelta(days=1)] = 1  # day after Thanksgiving
        named[date(y, 12, 24)] = 2
        named[date(y, 12, 31)] = 3
        named[_easter(y)] = 4
        named[date(y, 10, 31)] = 5
        named[nov1 + timedelta(days=(6 - nov1.weekday()) % 7)] = (
            6  # NYC Marathon: first Sunday of Nov
        )
        jun30 = date(y, 6, 30)
        named[jun30 - timedelta(days=(jun30.weekday() + 1) % 7)] = (
            7  # Pride March: last Sunday of June
        )
        stp = date(y, 3, 17)
        named[stp - timedelta(days=1) if stp.weekday() == 6 else stp] = 8  # St Patrick's parade
    d = uniq.to_numpy("datetime64[D]")
    nxt = np.searchsorted(fed, d, "left")
    prv = np.searchsorted(fed, d, "right") - 1
    table = pd.DataFrame({"observance": [named.get(pd.Timestamp(x).date(), 0) for x in d],
                          "days_to_holiday": np.minimum((fed[nxt] - d).astype(int), 30),
                          "days_since_holiday": np.minimum((d - fed[prv]).astype(int), 30)},
                         index=uniq)  # fmt: skip
    k = pd.to_datetime(days)
    return pd.DataFrame({c: k.map(table[c]).to_numpy() for c in table}, index=days.index)


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(y, month, day + 1)


def build_group(name: str, rows: pd.DataFrame, tables: dict[str, pd.DataFrame],
                boroughs: dict[int, str]) -> pd.DataFrame:  # fmt: skip
    """Columns of one group for `rows` (needs origin, target_time, zone). Point-in-time throughout."""
    o, t, z = rows["origin"], rows["target_time"], rows["zone"]
    idx = rows.index
    if name == "calendar_ext":
        return observances(t.dt.normalize())
    if name == "weather_obs":
        w = tables["weather_obs"].sort_values("hour").copy()
        w["precip_3h"] = w.set_index("hour")["precip"].rolling("3h").sum().to_numpy()
        cols = ["temp", "precip", "precip_3h", "wind", "visibility", "snow_depth"]
        f = latest(w, o, cols, timedelta(hours=6))
        f.columns = GROUPS["weather_obs"]
        return f
    if name == "weather_oracle":  # observed weather AT the target hour: a ceiling, never a feature
        v = tables["weather_obs"].set_index("hour")
        return pd.DataFrame({new: t.map(v[c]).to_numpy(float) for new, c in
                             zip(ORACLE, ["temp", "precip", "snow_depth"], strict=True)}, index=idx)  # fmt: skip
    if name == "weather_fcst":
        f = at_hour(tables["weather_fcst"], t, o, FCST_VARS)
        f.columns = GROUPS["weather_fcst"]
        return f
    if name == "congestion":
        c = tables["congestion"]
        last = latest(c, o, ["entries"], timedelta(hours=6))["entries"].to_numpy()
        wk = at_hour(c, t - timedelta(days=7), o, ["entries"])["entries"].to_numpy()
        return pd.DataFrame({"toll_active": (t >= TOLL_START).astype("int8").to_numpy(),
                             "crz_entries_last": last, "crz_entries_last_week": wk}, index=idx)  # fmt: skip
    if name == "transit":
        a = tables["transit"]
        sub, bt = a[a["agency"] == "NYCT Subway"], a[a["agency"] == "BT"]
        h1, h3 = timedelta(hours=1), timedelta(hours=3)
        # Outside the archive (it ends 2026-08-11) a count of 0 would be false: NaN instead.
        covered = (
            (o >= a["available_at"].min() + h3) & (o <= a["available_at"].max() + h1)
        ).to_numpy()
        f = pd.DataFrame({"subway_alerts_1h": count_between(sub["available_at"], o, h1),
                             "subway_alerts_3h": count_between(sub["available_at"], o, h3),
                             "subway_severe_3h": count_between(sub.loc[sub["severe"] == 1, "available_at"], o, h3),
                             "bt_alerts_3h": count_between(bt["available_at"], o, h3)},
                         index=idx).astype(float)  # fmt: skip
        f.loc[~covered] = np.nan
        return f
    if name == "sports":
        g = tables["sports"]
        g = g[g["status"].ne("STATUS_CANCELED")]
        zone_key = g["zone"].fillna(-1).astype(int)
        pre = _hourly_counts(
            g["start"] - timedelta(hours=2), g["start"] - timedelta(hours=1), zone_key
        )
        post = _hourly_counts(
            g["start"] + timedelta(hours=2), g["start"] + timedelta(hours=4), zone_key
        )
        city = _hourly_counts(g["start"] - timedelta(hours=2), g["start"] + timedelta(hours=4),
                              pd.Series(0, index=g.index)).droplevel(0)  # fmt: skip
        # A game that touches the target hour starts before target + 2 h <= origin + 26 h, and its
        # schedule was known 30 days earlier (SCHEDULE_LEAD): always available at the origin.
        key = pd.MultiIndex.from_arrays([z.to_numpy(), t.to_numpy()])
        return pd.DataFrame({"game_zone_pre": pre.reindex(key).fillna(0).to_numpy(),
                             "game_zone_post": post.reindex(key).fillna(0).to_numpy(),
                             "games_city": t.map(city).fillna(0).to_numpy()}, index=idx)  # fmt: skip
    if name == "airport":
        a = tables["airport"]
        by_hour = a.groupby("hour")
        city_flights = pd.DataFrame(
            {"flights": by_hour["flights"].sum(), "available_at": by_hour["available_at"].max()}
        ).reset_index()
        tot = at_hour(city_flights, t, o, ["flights"])["flights"].to_numpy()
        zone_flights = np.zeros(len(rows))
        for ap, zone in AIRPORT_ZONES.items():
            sel = (z == zone).to_numpy()
            if sel.any():
                zone_flights[sel] = (
                    at_hour(a[a["airport"] == ap], t[sel], o[sel], ["flights"])["flights"]
                    .fillna(0)
                    .to_numpy()
                )
        return pd.DataFrame({"flights_zone": zone_flights, "flights_city": tot}, index=idx)
    if name == "permitted_events":
        e = tables["permitted_events"]
        by_b = _hourly_counts(e["start"], e["end"], e["event_borough"])
        city = by_b.groupby(level=1).sum()
        key = pd.MultiIndex.from_arrays([z.map(boroughs).to_numpy(), t.to_numpy()])
        # An event active at the target hour started <= target <= origin + 24 h, so it was known
        # by start - 7 d <= origin - 6 d: available at the origin for every horizon used here.
        return pd.DataFrame({"street_events_borough": by_b.reindex(key).fillna(0).to_numpy(),
                             "street_events_city": t.map(city).fillna(0).to_numpy()}, index=idx)  # fmt: skip
    raise ValueError(f"unknown group {name!r}")


def add_external(df: pd.DataFrame, tables: dict[str, pd.DataFrame], boroughs: dict[int, str],
                 groups: list[str]) -> pd.DataFrame:  # fmt: skip
    """Append the columns of `groups` (a source with no table yields NaN columns)."""
    parts = []
    for g in groups:
        cols = ORACLE if g == "weather_oracle" else GROUPS[g]
        source = "weather_obs" if g == "weather_oracle" else g
        if source not in tables and g != "calendar_ext":
            parts.append(pd.DataFrame(np.nan, index=df.index, columns=cols))
            continue
        parts.append(build_group(g, df, tables, boroughs).astype("float32"))
    return pd.concat([df, *parts], axis=1)
