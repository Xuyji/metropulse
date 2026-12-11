"""Silver/gold layers in DuckDB: data-quality accounting, the zone x hour panel, a wait-time sample.

Rules (docs/data_quality.md has the rationale):
- A trip is *rejected* (not counted) only when its pickup zone or pickup hour is unknown:
  missing pickup time, pickup zone outside 1..263, or pickup outside the file's month.
  Other problems are *flagged* and the trip still counts as completed.
- A wait time (pickup - request) is valid when request exists and 0 <= wait <= 3600 s.
- Timestamps are naive NYC wall-clock times. Hours are wall-clock hours; DST hours are labeled
  (``dst_gap`` does not exist, ``dst_overlap`` holds two physical hours) and excluded from modeling.
- A panel hour with zero trips citywide is *missing data* (NULL), never a genuine zero.
- Nothing is de-duplicated: identical rows can be legitimate separate trips.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from metropulse.config import Settings
from metropulse.contracts import check
from metropulse.ingest import bronze_dir
from metropulse.ops import atomic_dir, atomic_path, log, run_metadata, write_json
from metropulse.sources import month_range

NYC = ZoneInfo("America/New_York")
N_ZONES = 263  # 264 = "Unknown", 265 = "Outside of NYC" in the TLC zone lookup
MAX_WAIT_S = 3600

REJECT_SQL = f"""
CASE
  WHEN pickup_datetime IS NULL THEN 'missing_pickup_time'
  WHEN PULocationID NOT BETWEEN 1 AND {N_ZONES} OR PULocationID IS NULL THEN 'invalid_pickup_zone'
  WHEN strftime(pickup_datetime, '%Y-%m') <> file_month THEN 'pickup_outside_file_month'
END"""

FLAG_SQL = {
    # Not a rejection: on the DST fall-back night a real trip can end "before" it began in
    # wall-clock time (2024-11: 9,653 such trips, all around 2024-11-03 01:00).
    "dropoff_before_pickup": "dropoff_datetime < pickup_datetime",
    "missing_request_time": "request_datetime IS NULL",
    "pickup_before_request": "pickup_datetime < request_datetime",
    "wait_over_1h": f"epoch(pickup_datetime - request_datetime) > {MAX_WAIT_S}",
    "missing_on_scene_time": "on_scene_datetime IS NULL",
    "trip_time_mismatch_5min": "abs(epoch(dropoff_datetime - pickup_datetime) - trip_time) > 300",
    "invalid_dropoff_zone": f"DOLocationID NOT BETWEEN 1 AND {N_ZONES}",
    "nonpositive_miles": "trip_miles <= 0",
    "miles_over_100": "trip_miles > 100",
    "trip_over_6h": "trip_time > 21600",
    "negative_fare": "base_passenger_fare < 0",
}


def hour_status(start: datetime, end: datetime) -> list[tuple[datetime, str]]:
    """Every naive wall-clock hour in [start, end), labeled ok / dst_gap / dst_overlap."""
    out: list[tuple[datetime, str]] = []
    h = start
    while h < end:
        aware = h.replace(tzinfo=NYC)
        if aware.astimezone(ZoneInfo("UTC")).astimezone(NYC).replace(tzinfo=None) != h:
            status = "dst_gap"  # e.g. 02:00 on the spring-forward Sunday never happens
        elif aware.utcoffset() != h.replace(tzinfo=NYC, fold=1).utcoffset():
            status = "dst_overlap"  # e.g. 01:00 on the fall-back Sunday happens twice
        else:
            status = "ok"
        out.append((h, status))
        h += timedelta(hours=1)
    return out


def _connect(settings: Settings, db_path: Path | str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={settings.compute.threads}")
    con.execute(f"SET memory_limit='{settings.compute.memory_limit}'")
    con.execute("SET enable_progress_bar=false")
    con.execute(
        f"SET preserve_insertion_order={str(settings.compute.preserve_insertion_order).lower()}"
    )
    return con


# ---------------------------------------------------------------- the SQL (shared by both builds)


def silver_sql(files: list[Path], sample_fraction: float) -> str:
    file_list = ", ".join(f"'{f.as_posix()}'" for f in files)
    keep = int(sample_fraction * 1_000_000)
    # Deterministic hash sample (same rows every run, any thread count).
    sample = (
        ""
        if keep >= 1_000_000
        else f"AND hash(pickup_datetime, request_datetime, PULocationID, DOLocationID, trip_time)"
        f" % 1000000 < {keep}"
    )
    return f"""
        CREATE OR REPLACE VIEW silver_trips AS
        SELECT *, {REJECT_SQL} AS reject_reason
        FROM (
          SELECT hvfhs_license_num, request_datetime, on_scene_datetime, pickup_datetime,
                 dropoff_datetime, PULocationID::INTEGER AS PULocationID,
                 DOLocationID::INTEGER AS DOLocationID, trip_miles, trip_time, base_passenger_fare,
                 regexp_extract(filename, '(\\d{{4}}-\\d{{2}})\\.parquet$', 1) AS file_month
          FROM read_parquet([{file_list}], filename = true, union_by_name = true)
          WHERE TRUE {sample}
        )"""


def _dq_sql() -> str:
    flag_cols = ",\n".join(
        f"count(*) FILTER (WHERE {cond}) AS {name}" for name, cond in FLAG_SQL.items()
    )
    return f"""
        SELECT file_month AS month, count(*) AS input_rows,
               count(*) FILTER (WHERE reject_reason IS NULL) AS accepted_rows,
               count(*) FILTER (WHERE reject_reason = 'missing_pickup_time') AS rej_missing_pickup_time,
               count(*) FILTER (WHERE reject_reason = 'invalid_pickup_zone') AS rej_invalid_pickup_zone,
               count(*) FILTER (WHERE reject_reason = 'pickup_outside_file_month') AS rej_pickup_outside_file_month,
               {flag_cols}
        FROM silver_trips GROUP BY ALL ORDER BY month"""  # fmt: skip


def _zone_hour_select() -> str:
    return f"""
        SELECT PULocationID AS zone, date_trunc('hour', pickup_datetime) AS hour,
               count(*) AS trips,
               count(wait_s) AS wait_n,
               quantile_cont(wait_s, 0.1) AS wait_p10,
               quantile_cont(wait_s, 0.5) AS wait_p50,
               quantile_cont(wait_s, 0.9) AS wait_p90
        FROM (SELECT *, CASE WHEN epoch(pickup_datetime - request_datetime) BETWEEN 0 AND {MAX_WAIT_S}
                             THEN epoch(pickup_datetime - request_datetime) END AS wait_s
              FROM silver_trips WHERE reject_reason IS NULL)
        GROUP BY ALL"""


def _wait_select(wait_keep: int) -> str:
    return f"""
        SELECT PULocationID AS zone, hvfhs_license_num AS license, request_datetime,
               epoch(pickup_datetime - request_datetime) AS wait_s
        FROM silver_trips
        WHERE reject_reason IS NULL
          AND epoch(pickup_datetime - request_datetime) BETWEEN 0 AND {MAX_WAIT_S}
          AND hash(request_datetime, pickup_datetime, PULocationID, trip_time) % 1000000 < {wait_keep}
          AND strftime(request_datetime, '%Y-%m') = file_month"""


def _panel_sql() -> str:
    """Built at call time: N_ZONES is read when the build runs."""
    return f"""
        CREATE TABLE panel AS
        WITH city AS (SELECT hour, sum(trips) AS city_trips FROM zone_hour GROUP BY hour),
             grid AS (SELECT z.zone, h.hour, h.dst_status
                      FROM range(1, {N_ZONES + 1}) z(zone), hours h)
        SELECT g.zone::INTEGER AS zone, g.hour,
               CASE WHEN g.dst_status <> 'ok' THEN g.dst_status
                    WHEN coalesce(c.city_trips, 0) = 0 THEN 'no_data' ELSE 'ok' END AS status,
               CASE WHEN g.dst_status = 'ok' AND coalesce(c.city_trips, 0) > 0
                    THEN coalesce(zh.trips, 0) END AS trips,
               zh.wait_n, zh.wait_p10, zh.wait_p50, zh.wait_p90
        FROM grid g LEFT JOIN city c USING (hour) LEFT JOIN zone_hour zh USING (zone, hour)
        ORDER BY zone, hour"""


def sql_hashes(sample_fraction: float, wait_keep: int) -> dict[str, str]:
    """SHA-256 of every statement the build runs (recorded in the run record)."""
    texts = {"silver": silver_sql([Path("<file>")], sample_fraction), "data_quality": _dq_sql(),
             "zone_hour": _zone_hour_select(), "panel": _panel_sql(), "wait_sample": _wait_select(wait_keep)}  # fmt: skip
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in texts.items()}


def panel_sorted(path: Path) -> bool:
    """True if the file's rows are in (zone, hour) order: the order consumers and the Parquet
    row-group statistics rely on, which an order-insensitive fingerprint cannot see."""
    import numpy as np
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["zone", "hour"])
    z = t.column("zone").to_numpy()
    h = t.column("hour").to_numpy().astype("int64")
    if len(z) < 2:
        return True
    dz, dh = np.diff(z), np.diff(h)
    return bool(((dz > 0) | ((dz == 0) & (dh > 0))).all())


def fingerprint(con: duckdb.DuckDBPyConnection, table: str) -> dict[str, Any]:
    """Order-insensitive content fingerprint: row count and the sum of row hashes."""
    n, h = con.execute(
        f"SELECT count(*), coalesce(sum(hash(t))::HUGEINT, 0) FROM {table} t"
    ).fetchone()  # type: ignore[misc]
    return {"rows": int(n), "hash_sum": str(h)}


# ---------------------------------------------------------------- incremental per-month parts


def _part_key(f: Path, sample_fraction: float, wait_keep: int, manifest: dict[str, Any]) -> str:
    """Size and modification time catch a changed file; the ingest manifest's SHA-256 (when the
    file is listed) also catches a rewrite that keeps both."""
    st = f.stat()
    payload = {"sha256": manifest.get(f.name, {}).get("sha256"),"file": f.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "duckdb": duckdb.__version__,
               "sql": sql_hashes(sample_fraction, wait_keep)}  # fmt: skip
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build_parts(
    settings: Settings, files: list[Path], parts_dir: Path, wait_keep: int
) -> dict[str, list[str]]:
    """Per month: zone-hour aggregates, data-quality counts and the wait sample from that
    month's file alone. Correct because trips outside their file's month are rejected, so no
    per-month result depends on another file. A part is rebuilt only when its key (file size
    and modification time, SQL, sampling, DuckDB version) changed."""
    rebuilt, reused = [], []
    mpath = files[0].parent / "_manifest.json" if files else None
    manifest = (
        json.loads(mpath.read_text("utf-8")).get("files", {}) if mpath and mpath.exists() else {}
    )
    for f in files:
        month = f.stem.rsplit("_", 1)[-1]
        d = parts_dir / month
        key = _part_key(f, settings.data.sample_fraction, wait_keep, manifest)
        marker = d / "key.json"
        if marker.exists() and json.loads(marker.read_text("utf-8"))["key"] == key:
            reused.append(month)
            continue
        with atomic_dir(d) as tmp:
            con = _connect(settings, ":memory:")
            try:
                con.execute(silver_sql([f], settings.data.sample_fraction))
                con.execute(_dq_sql()).df().to_json(tmp / "dq.json", orient="records")
                con.execute(
                    f"COPY ({_zone_hour_select()}) TO '{(tmp / 'zone_hour.parquet').as_posix()}' (FORMAT parquet)"
                )
                con.execute(
                    f"COPY ({_wait_select(wait_keep)}) TO '{(tmp / 'wait.parquet').as_posix()}' (FORMAT parquet)"
                )
            finally:
                con.close()
            (tmp / "key.json").write_text(
                json.dumps({"key": key}), encoding="utf-8"
            )  # last: part complete
        rebuilt.append(month)
    return {"rebuilt": rebuilt, "reused": reused}


# ---------------------------------------------------------------- build


def build(
    settings: Settings, bronze: Path | None = None, incremental: bool = False
) -> dict[str, Any]:
    """Build silver/gold tables from bronze Parquet. Returns the run record (also written to disk).
    `incremental` reuses unchanged per-month parts (ADR-0019 E4); outputs are identical to a
    full build (same SQL; checked by table fingerprints in the tests)."""
    started = time.perf_counter()
    run_info = run_metadata(settings)  # at the start: describes the code that ran, not its outputs
    src = bronze or bronze_dir(settings)
    months = month_range(settings.data.start_month, settings.data.end_month)
    files = [src / f"{settings.data.dataset}_tripdata_{m}.parquet" for m in months]
    if missing := [f.name for f in files if not f.exists()]:
        raise FileNotFoundError(f"bronze files missing (run `metropulse ingest`): {missing}")
    gold = settings.paths.data_dir / "gold" / settings.profile
    gold.mkdir(parents=True, exist_ok=True)
    wait_keep = int(settings.model.wait_sample_fraction * 1_000_000)
    parts: dict[str, list[str]] = {}
    # Every output is built under a temporary name and moved into place only if the whole build
    # succeeds: an interrupted run leaves the previous warehouse and gold files untouched.
    with ExitStack() as stack:
        con = _connect(settings, stack.enter_context(atomic_path(gold / "warehouse.duckdb")))
        try:
            if incremental:
                pdir = gold / "parts"
                parts = build_parts(settings, files, pdir, wait_keep)
                month_dirs = [pdir / f.stem.rsplit("_", 1)[-1] for f in files]
                zh = ", ".join(f"'{(d / 'zone_hour.parquet').as_posix()}'" for d in month_dirs)
                ws = ", ".join(f"'{(d / 'wait.parquet').as_posix()}'" for d in month_dirs)
                con.execute(f"CREATE TABLE zone_hour AS SELECT * FROM read_parquet([{zh}])")
                con.execute(f"CREATE TABLE wait_sample AS SELECT * FROM read_parquet([{ws}])")
                dq = pd.concat([pd.read_json(d / "dq.json", orient="records") for d in month_dirs],
                               ignore_index=True).sort_values("month").reset_index(drop=True)  # fmt: skip
            else:
                con.execute(silver_sql(files, settings.data.sample_fraction))
                dq = con.execute(_dq_sql()).df()
                con.execute(f"CREATE TABLE zone_hour AS {_zone_hour_select()}")

            d = settings.data
            hours = hour_status(
                datetime(d.first_day.year, d.first_day.month, 1),
                datetime.combine(d.last_day + timedelta(days=1), datetime.min.time()),
            )
            con.execute("CREATE TABLE hours (hour TIMESTAMP, dst_status VARCHAR)")
            con.executemany("INSERT INTO hours VALUES (?, ?)", hours)
            con.execute(_panel_sql())
            if not incremental:
                con.execute(f"CREATE TABLE wait_sample AS {_wait_select(wait_keep)}")

            lookup = src / "taxi_zone_lookup.csv"
            con.execute(
                f"CREATE TABLE zones AS SELECT * FROM read_csv('{lookup.as_posix()}', header = true)"
            )
            for table in ("panel", "wait_sample", "zones"):
                tmp = stack.enter_context(atomic_path(gold / f"{table}.parquet"))
                # The panel's order is written explicitly: with preserve_insertion_order off,
                # COPY may reorder rows even from an ORDER BY table (ADR-0019 E1).
                src_sql = "(SELECT * FROM panel ORDER BY zone, hour)" if table == "panel" else table
                con.execute(f"COPY {src_sql} TO '{tmp.as_posix()}' (FORMAT parquet)")
                if table == "panel" and not panel_sorted(tmp):
                    raise RuntimeError("panel.parquet is not sorted by (zone, hour)")
                check(
                    table, tmp, complete=True
                )  # nothing that breaks the contract replaces the previous output

            counts = {
                t: con.execute(f"SELECT count(*) FROM {t}").fetchall()[0][0]
                for t in ("panel", "wait_sample")
            }
            status = dict(con.execute("SELECT status, count(*) FROM panel GROUP BY 1").fetchall())
            prints = {t: fingerprint(con, t) for t in ("panel", "wait_sample", "zone_hour")}
        finally:
            con.close()
    record: dict[str, Any] = {
        "profile": settings.profile,
        "months": months,
        "sample_fraction": settings.data.sample_fraction,
        "input_rows": int(dq["input_rows"].sum()),
        "accepted_rows": int(dq["accepted_rows"].sum()),
        "rejected_rows": int(dq["input_rows"].sum() - dq["accepted_rows"].sum()),
        "output_rows": counts,
        "panel_status_counts": {k: int(v) for k, v in status.items()},
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "monthly": json.loads(dq.to_json(orient="records")),
        "mode": "incremental" if incremental else "full",
        "parts": parts,
        "fingerprints": prints,
        "sql_sha256": sql_hashes(settings.data.sample_fraction, wait_keep),
        "duckdb": duckdb.__version__,
    }
    out = settings.paths.reports_dir / "generated" / "actual" / settings.profile
    out.mkdir(parents=True, exist_ok=True)
    record["run"] = run_info
    write_json(out / "warehouse_run.json", record)
    log("warehouse.built", profile=settings.profile, input_rows=record["input_rows"],
        rejected_rows=record["rejected_rows"], seconds=record["runtime_seconds"], mode=record["mode"])  # fmt: skip
    return record
