"""Phase 3 data (ADR-0015): daily aggregates of the trip records for the congestion pricing study.

    metropulse --profile extended policy --stage aggregate   # one DuckDB pass per month
    metropulse --profile extended policy --stage analyse
    metropulse --profile extended policy --stage report

Add `--extension` to each stage for the 2026 extension (ADR-0015 amendment 13).

Two tables, both at day x pickup zone (New York local time):
- flows: by destination class and hour band, with the count of trips that carried the toll
  charge (`cbd_congestion_fee` > 0, recorded from 2025-01). Used for the geography check,
  borough shares and destination mix.
- units: the analysis panel. A pickup zone-day belongs to one unit kind:
    treated    pickup in a toll-zone taxi zone (all its trips are charged)
    control    pickup and drop-off in the Bronx, Brooklyn, Queens or Staten Island, no airport
    spill_mn   pickup in Manhattan above 60th St, drop-off outside the toll zone
    spill_air  pickup at JFK or LaGuardia, drop-off outside the toll zone
  with trips, median wait (request -> pickup), median duration, and the miles and hours of trips
  that also end inside the same kind (for speed).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from metropulse.config import Settings
from metropulse.ops import log, write_json
from metropulse.sources import month_range

POLICY_START = pd.Timestamp("2025-01-05")
ANNOUNCED = pd.Timestamp("2024-11-14")
AIRPORTS = (1, 132, 138)  # Newark, JFK, LaGuardia
OUTER = ("Bronx", "Brooklyn", "Queens", "Staten Island")
WAIT_MAX_MIN, DUR_MIN_S, DUR_MAX_S = 120, 60, 4 * 3600  # recording errors outside these bounds


@dataclass(frozen=True)
class Study:
    """One run of the ADR-0015 plan: the output folder name and the last month it reads."""

    folder: str
    end_month: str

    @property
    def year(self) -> int:
        """The policy year compared with 2024."""
        return int(self.end_month[:4])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Period(self.end_month, freq="M").end_time.normalize()


MAIN = Study("phase3", "2025-12")
EXTENSION = Study("phase3_2026", "2026-10")  # amendment 13: only after the holdout is scored


def policy_dir(settings: Settings, study: Study = MAIN) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / study.folder
    d.mkdir(parents=True, exist_ok=True)
    return d


def cbd_zones(settings: Settings) -> list[int]:
    path = settings.paths.data_dir / "bronze" / "external" / "raw" / "policy" / "cbd_taxi_zones.csv"
    with path.open(encoding="utf-8") as f:
        return sorted(int(r["Taxi Zone"]) for r in csv.DictReader(f))


def study_months(settings: Settings, study: Study = MAIN) -> list[str]:
    end = min(settings.data.end_month, study.end_month)
    return month_range(settings.data.start_month, end)


def _sql(path: Path, cbd: list[int], zones: pd.DataFrame, has_fee: bool) -> tuple[str, str]:
    cbd_list = ",".join(map(str, cbd))
    air = ",".join(map(str, AIRPORTS))
    manhattan = ",".join(str(z) for z in zones.loc[zones["Borough"] == "Manhattan", "LocationID"])
    outer = ",".join(
        str(z) for z in zones.loc[zones["Borough"].isin(OUTER), "LocationID"] if z not in AIRPORTS
    )
    p = str(path).replace("'", "''")
    base = f"""
        WITH t AS (
          SELECT CAST(pickup_datetime AS DATE) AS date, PULocationID AS pu, DOLocationID AS dz,
                 hour(pickup_datetime) < 5 AS overnight,
                 date_diff('second', request_datetime, pickup_datetime) / 60.0 AS wait_min,
                 trip_time, trip_miles,
                 {"COALESCE(cbd_congestion_fee, 0)" if has_fee else "0"} AS fee
          FROM read_parquet('{p}')
          WHERE pickup_datetime IS NOT NULL AND PULocationID IS NOT NULL
        ), c AS (
          SELECT *,
            CASE WHEN dz IN ({cbd_list}) THEN 'cbd' WHEN dz IN ({air}) THEN 'airport'
                 WHEN dz IN ({manhattan}) THEN 'manhattan_north' WHEN dz IN ({outer}) THEN 'outer'
                 ELSE 'other' END AS do_class,
            CASE WHEN pu IN ({cbd_list}) THEN 'treated'
                 WHEN pu IN ({outer}) AND dz IN ({outer}) THEN 'control'
                 WHEN pu IN ({manhattan}) AND dz NOT IN ({cbd_list}) THEN 'spill_mn'
                 WHEN pu IN (132, 138) AND dz NOT IN ({cbd_list}) THEN 'spill_air' END AS kind,
            CASE WHEN pu IN ({cbd_list}) THEN dz IN ({cbd_list})
                 WHEN pu IN ({outer}) THEN dz IN ({outer}) ELSE FALSE END AS within_kind
          FROM t
        )"""
    flows = (
        base
        + """
        SELECT date, pu, do_class, overnight, count(*) AS trips,
               count(*) FILTER (WHERE fee > 0) AS fee_trips, sum(fee) AS fee_sum
        FROM c GROUP BY ALL ORDER BY ALL"""
    )
    units = base + f"""
        SELECT date, pu, kind, count(*) AS trips, count(*) FILTER (WHERE overnight) AS trips_overnight,
          quantile_cont(wait_min, 0.5) FILTER (WHERE wait_min BETWEEN 0 AND {WAIT_MAX_MIN}) AS wait_p50,
          quantile_cont(trip_time, 0.5) FILTER (WHERE trip_time BETWEEN {DUR_MIN_S} AND {DUR_MAX_S}) AS dur_p50_s,
          sum(trip_miles) FILTER (WHERE within_kind AND trip_time BETWEEN {DUR_MIN_S} AND {DUR_MAX_S}) AS within_miles,
          sum(trip_time) FILTER (WHERE within_kind AND trip_time BETWEEN {DUR_MIN_S} AND {DUR_MAX_S}) / 3600.0 AS within_hours
        FROM c WHERE kind IS NOT NULL GROUP BY ALL ORDER BY ALL"""  # fmt: skip
    return flows, units


def aggregate(settings: Settings, zones: pd.DataFrame, study: Study = MAIN) -> dict[str, int]:
    """One pass per month (memory stays bounded); months already done are reused."""
    if study != MAIN:
        from metropulse import phase1

        if not (phase1.out_dir(settings) / "holdout.json").exists():
            raise RuntimeError(
                "the 2026 extension runs only after the holdout is scored (ADR-0015)"
            )
    months = study_months(settings, study)
    out = policy_dir(settings)  # the monthly files are shared by both studies
    cbd = cbd_zones(settings)
    bronze = settings.paths.data_dir / "bronze"
    con = duckdb.connect()
    con.execute(f"SET threads={settings.compute.threads}")
    con.execute(f"SET memory_limit='{settings.compute.memory_limit}'")
    for month in months:
        flows_p, units_p = out / f"flows_{month}.parquet", out / f"units_{month}.parquet"
        key_p = out / f"month_{month}.key"
        src = bronze / f"{settings.data.dataset}_tripdata_{month}.parquet"
        cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src.as_posix()}')").df()[
            "column_name"
        ]
        has_fee = "cbd_congestion_fee" in set(cols)
        flows, units = _sql(src, cbd, zones, has_fee)
        # reuse a month only if it was built by this exact SQL from this exact file
        st = src.stat()
        key = hashlib.sha256(
            "|".join([flows, units, str(st.st_size), str(st.st_mtime_ns)]).encode()
        ).hexdigest()
        if (
            flows_p.exists()
            and units_p.exists()
            and key_p.exists()
            and key_p.read_text("utf-8") == key
        ):
            continue
        con.execute(flows).df().to_parquet(flows_p)
        con.execute(units).df().to_parquet(units_p)
        key_p.write_text(key, encoding="utf-8")  # last: the month is complete
        log("policy.aggregate", month=month)
    con.close()
    flows_all = pd.concat(
        [pd.read_parquet(out / f"flows_{m}.parquet") for m in months], ignore_index=True
    )
    units_all = pd.concat(
        [pd.read_parquet(out / f"units_{m}.parquet") for m in months], ignore_index=True
    )
    out = policy_dir(settings, study)
    flows_all.to_parquet(out / "flows.parquet")
    units_all.to_parquet(out / "units.parquet")
    info = {"months": len(months), "flow_rows": len(flows_all), "unit_rows": len(units_all),
            "trips": int(flows_all["trips"].sum()), "cbd_zones": cbd}  # fmt: skip
    write_json(out / "aggregate.json", info)
    return {k: v for k, v in info.items() if isinstance(v, int)}
