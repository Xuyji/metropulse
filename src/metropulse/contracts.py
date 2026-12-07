"""Data contracts: the bronze TLC files (checked by ingest) and the gold tables (the interface
between the warehouse and everything after it).

The warehouse checks its output (schema, row validity, completeness) before moving it into
place; research, reliability, fleet and serving check schema and row validity before reading.
A violation raises ContractError naming the file and every failed rule. Checks run in DuckDB on the Parquet files, so they never load a table.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------- gold table rules

SCHEMAS: dict[str, dict[str, str]] = {
    "panel": {"zone": "int32", "hour": "timestamp[us]", "status": "string", "trips": "int64",
              "wait_n": "int64", "wait_p10": "double", "wait_p50": "double", "wait_p90": "double"},
    "wait_sample": {"zone": "int32", "license": "string", "request_datetime": "timestamp[us]",
                    "wait_s": "double"},
    "zones": {"LocationID": "int64", "Borough": "string", "Zone": "string", "service_zone": "string"},
}  # fmt: skip

# Each rule is a query returning the number of violating rows (0 = pass).
RULES: dict[str, dict[str, str]] = {
    "panel": {
        "(zone, hour) unique": "SELECT count(*) - count(DISTINCT (zone, hour)) FROM t",
        "zone in 1..263": "SELECT count(*) FROM t WHERE zone NOT BETWEEN 1 AND 263 OR zone IS NULL",
        "hour not null": "SELECT count(*) FROM t WHERE hour IS NULL",
        "status allowed": "SELECT count(*) FROM t WHERE status NOT IN ('ok', 'no_data', 'dst_gap', 'dst_overlap') OR status IS NULL",
        "trips present exactly when status = ok": "SELECT count(*) FROM t WHERE (status = 'ok') <> (trips IS NOT NULL)",
        "trips >= 0": "SELECT count(*) FROM t WHERE trips < 0",
        # quantile_cont interpolation on tied values can be off by ~1e-13 s, hence the 1 microsecond slack
        "wait quantiles ordered": "SELECT count(*) FROM t WHERE NOT (wait_p10 <= wait_p50 + 1e-6 AND wait_p50 <= wait_p90 + 1e-6)",
        "wait_n <= trips": "SELECT count(*) FROM t WHERE wait_n > trips",
    },
    "wait_sample": {
        "zone in 1..263": "SELECT count(*) FROM t WHERE zone NOT BETWEEN 1 AND 263 OR zone IS NULL",
        "wait_s in 0..3600": "SELECT count(*) FROM t WHERE wait_s NOT BETWEEN 0 AND 3600 OR wait_s IS NULL",
        "request_datetime not null": "SELECT count(*) FROM t WHERE request_datetime IS NULL",
    },
    "zones": {
        "LocationID unique": "SELECT count(*) - count(DISTINCT LocationID) FROM t",
    },
}  # fmt: skip

# Completeness of the full-city output. Checked where the warehouse writes the tables; readers
# check schema and row validity only, so tests can use small zone subsets.
COMPLETENESS: dict[str, dict[str, str]] = {
    "panel": {"every zone has every hour": "SELECT count(*) FROM (SELECT hour FROM t GROUP BY hour HAVING count(*) <> 263)"},
    "wait_sample": {},
    "zones": {"covers zones 1..263": "SELECT 263 - count(DISTINCT LocationID) FROM t WHERE LocationID BETWEEN 1 AND 263"},
}  # fmt: skip


class ContractError(ValueError):
    pass


# ---------------------------------------------------------------- bronze: TLC source files

# Contract verified against real file footers (2023-01, 2024-08, 2024-12, 2025-01, 2025-02, 2025-12).
# Type *families* are checked, so the observed INT64 -> INT32 change of the location IDs passes.
REQUIRED: dict[str, Callable[[pa.DataType], bool]] = {
    "hvfhs_license_num": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
    "request_datetime": pa.types.is_timestamp,
    "on_scene_datetime": pa.types.is_timestamp,
    "pickup_datetime": pa.types.is_timestamp,
    "dropoff_datetime": pa.types.is_timestamp,
    "PULocationID": pa.types.is_integer,
    "DOLocationID": pa.types.is_integer,
    "trip_miles": pa.types.is_floating,
    "trip_time": pa.types.is_integer,
    "base_passenger_fare": pa.types.is_floating,
}
# Columns known to appear only in some years. Anything else new is recorded, not rejected.
KNOWN_OPTIONAL = {"cbd_congestion_fee"}  # from 2025-01 (Manhattan congestion pricing)


def check_trip_file(path: Path) -> dict[str, Any]:
    """Validate a Parquet file against REQUIRED; return its schema facts for the manifest."""
    schema = pq.read_schema(path)
    types = {f.name: f.type for f in schema}
    problems = [c for c in REQUIRED if c not in types]
    problems += [
        f"{c}: {types[c]}" for c, ok in REQUIRED.items() if c in types and not ok(types[c])
    ]
    if problems:
        raise ContractError(f"{path.name} violates the schema contract: {problems}")
    known = set(REQUIRED) | KNOWN_OPTIONAL
    return {
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "columns": {n: str(t) for n, t in types.items()},
        "unexpected_columns": sorted(n for n in types if n not in known and not _legacy(n)),
    }


ZONE_COLUMNS = ["LocationID", "Borough", "Zone", "service_zone"]


def check_zone_lookup(path: Path) -> dict[str, Any]:
    """The zone lookup must have the expected columns and cover zones 1..263."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0]) if rows else []
    if missing := [c for c in ZONE_COLUMNS if c not in header]:
        raise ContractError(f"{path.name} lacks columns {missing}; found {header}")
    ids = {int(r["LocationID"]) for r in rows if r["LocationID"].strip().isdigit()}
    if absent := sorted(set(range(1, 264)) - ids):
        raise ContractError(f"{path.name} lacks zone ids {absent[:10]}")
    return {"rows": len(rows), "columns": dict.fromkeys(header, "string")}


def _legacy(name: str) -> bool:
    # Columns present in every observed year but outside the modeling contract.
    return name in {
        "dispatching_base_num", "originating_base_num", "tolls", "bcf", "sales_tax",
        "congestion_surcharge", "airport_fee", "tips", "driver_pay", "shared_request_flag",
        "shared_match_flag", "access_a_ride_flag", "wav_request_flag", "wav_match_flag",
    }  # fmt: skip


# ---------------------------------------------------------------- gold table checks


def violations(table: str, path: Path, *, complete: bool = False) -> list[str]:
    """Every failed rule for one gold table file; empty when it meets its contract."""
    if not path.exists():
        return [f"{path} does not exist"]
    have = {f.name: str(f.type) for f in pq.read_schema(path)}
    problems = [f"column {c}: expected {t}, found {have.get(c, 'missing')}"
                for c, t in SCHEMAS[table].items() if have.get(c) != t]  # fmt: skip
    if problems:  # the rules assume the schema
        return problems
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{path.as_posix()}')")
        rules = RULES[table] | (COMPLETENESS[table] if complete else {})
        for rule, sql in rules.items():
            n = con.execute(sql).fetchall()[0][0]
            if n:
                problems.append(f"{rule}: {n} violating rows")
    finally:
        con.close()
    return problems


def check(table: str, path: Path, *, complete: bool = False) -> Path:
    problems = violations(table, path, complete=complete)
    if problems:
        raise ContractError(f"gold table {table!r} breaks its contract: " + "; ".join(problems))
    return path
