"""Phase 7 benchmarks (ADR-0019). Run on an idle machine only:

    uv run python benchmarks/phase7.py                 # every experiment
    uv run python benchmarks/phase7.py --exp E2 --exp E3

Each case runs in a fresh child process (the ADR-0011 harness in benchmarks/run.py), so peak
memory is per case. Everything is measured on this one machine; Spark runs in local mode.
Only 2023-2025 bronze files are read (the 2026 holdout is not opened).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ROOT, environment, pct, peak_rss_mb, scratch_settings

MONTHS_BY_SIZE = {1: ("2025-06", "2025-06"), 3: ("2025-04", "2025-06"), 7: ("2024-12", "2025-06"),
                  12: ("2025-01", "2025-12"), 24: ("2024-01", "2025-12"), 36: ("2023-01", "2025-12")}  # fmt: skip
PILOT = MONTHS_BY_SIZE[7]


def _settings(months: tuple[str, str], tmp: Path, threads: int = 12, memory: str = "20GB",
              preserve: bool = True) -> Any:  # fmt: skip
    s = scratch_settings("extended", months, tmp)
    compute = s.compute.model_copy(update={"threads": threads, "memory_limit": memory,
                                           "preserve_insertion_order": preserve})  # fmt: skip
    return s.model_copy(update={"compute": compute})


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _process_peak_mb(pid: int) -> float:
    """Peak working set of another process (the Spark JVM), Windows only."""
    import ctypes
    from ctypes import wintypes as w

    class Counters(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    *[(n, ctypes.c_size_t) for n in ("WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                                      "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                                      "PagefileUsage", "PeakPagefileUsage")]]  # fmt: skip

    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    h = k32.OpenProcess(0x0410, False, pid)  # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
    c = Counters()
    c.cb = ctypes.sizeof(c)
    psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    k32.CloseHandle(h)
    return float(c.PeakWorkingSetSize) / 2**20


# ---------------------------------------------------------------- E1, E4, E5, E9, E10: warehouse


def case_build(arg: dict[str, Any]) -> dict[str, Any]:
    """Warehouse build. mode: full | incremental_cold | incremental_add_one | incremental_noop."""
    from metropulse.warehouse import build

    months = tuple(arg["months"])
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
        s = _settings(
            months,
            Path(tmp),
            arg.get("threads", 12),
            arg.get("memory", "20GB"),
            arg.get("preserve", True),
        )
        mode = arg.get("mode", "full")
        if mode == "incremental_add_one":  # every month but the last already has its parts
            from metropulse.sources import month_range

            ms = month_range(*months)
            prev = s.model_copy(update={"data": s.data.model_copy(update={"end_month": ms[-2]})})
            build(prev, incremental=True)
        if mode == "incremental_noop":
            build(s, incremental=True)
        bronze = _dir_bytes(s.paths.data_dir / "bronze")
        t = time.perf_counter()
        rec = build(s, incremental=mode != "full")
        secs = time.perf_counter() - t
        gold = s.paths.data_dir / "gold" / s.profile
        parts = _dir_bytes(gold / "parts") if (gold / "parts").exists() else 0
        gold_bytes = sum(f.stat().st_size for f in gold.glob("*.parquet"))
    return {"months": len(rec["months"]), "mode": mode, "threads": s.compute.threads,
            "memory_limit": s.compute.memory_limit, "preserve_insertion_order": s.compute.preserve_insertion_order,
            "input_rows": rec["input_rows"], "bronze_bytes": bronze, "gold_bytes": gold_bytes, "parts_bytes": parts,
            "seconds": secs, "rows_per_s": rec["input_rows"] / secs, "mb_per_s": bronze / 2**20 / secs,
            "parts": rec["parts"], "fingerprints": rec["fingerprints"]}  # fmt: skip


def case_explain(arg: dict[str, Any]) -> dict[str, Any]:
    """E1: DuckDB profile of the warehouse statements as the build runs them (materialised with
    CREATE TABLE ... AS, so nothing can be pruned; a count(*) wrapper let DuckDB drop unused
    aggregates). Operator time is summed over threads, so it can exceed wall time."""
    import duckdb

    from metropulse import warehouse as wh
    from metropulse.sources import month_range

    months = tuple(arg.get("months", PILOT))
    s = _settings(months, Path(tempfile.mkdtemp(dir=ROOT / "data")))
    files = [ROOT / "data" / "bronze" / f"fhvhv_tripdata_{m}.parquet" for m in month_range(*months)]
    con = duckdb.connect()
    con.execute(f"SET threads={s.compute.threads}; SET memory_limit='{s.compute.memory_limit}'")
    con.execute("SET enable_progress_bar=false")
    con.execute(wh.silver_sql(files, 1.0))
    out = {}
    for name, sql in (("data_quality", wh._dq_sql()), ("zone_hour", wh._zone_hour_select()),
                      ("wait_sample", wh._wait_select(10_000))):  # fmt: skip
        prof = Path(tempfile.mkdtemp(dir=ROOT / "data")) / "p.json"
        con.execute(f"PRAGMA enable_profiling='json'; PRAGMA profiling_output='{prof.as_posix()}'")
        t = time.perf_counter()
        con.execute(f"CREATE TABLE bench_{name} AS {sql}")
        secs = time.perf_counter() - t
        con.execute("PRAGMA disable_profiling")
        con.execute(f"DROP TABLE bench_{name}")
        tree = json.loads(prof.read_text("utf-8"))
        ops: list[dict[str, Any]] = []

        def walk(n: dict[str, Any], ops: list[dict[str, Any]] = ops) -> None:
            ops.append({"operator": n.get("operator_name") or n.get("operator_type"), "seconds": n.get("operator_timing", 0),
                        "rows": n.get("operator_cardinality", 0)})  # fmt: skip
            for c in n.get("children", []):
                walk(c)

        for c in tree.get("children", []):
            walk(c)
        out[name] = {
            "wall_seconds": secs,
            "operators": [o["operator"] for o in ops],
            "top_operators_time_summed_over_threads": sorted(
                ops, key=lambda o: -float(o["seconds"] or 0)
            )[:6],
        }
    return out


# ---------------------------------------------------------------- E2: gold panel layout


LAYOUT_QUERIES = {
    "one_zone_one_month": "SELECT sum(trips) FROM {src} WHERE zone = 132 AND hour >= '2025-06-01' AND hour < '2025-07-01'",
    "all_zones_one_day": "SELECT zone, sum(trips) FROM {src} WHERE hour >= '2025-06-15' AND hour < '2025-06-16' GROUP BY zone",
    "monthly_totals": "SELECT date_trunc('month', hour) m, sum(trips) FROM {src} GROUP BY m",
    "full_scan": "SELECT count(*), sum(trips), avg(wait_p50) FROM {src}",
}


def case_layout(arg: dict[str, Any]) -> dict[str, Any]:
    import duckdb

    panel = ROOT / "data" / "gold" / "extended" / "panel.parquet"
    tmp = Path(tempfile.mkdtemp(dir=ROOT / "data"))
    con = duckdb.connect()
    con.execute("SET threads=12; SET enable_progress_bar=false")
    con.execute(
        f"CREATE TABLE p AS SELECT * FROM read_parquet('{panel.as_posix()}') WHERE hour < '2026-01-01'"
    )
    con.execute("ALTER TABLE p ADD COLUMN year INTEGER; ALTER TABLE p ADD COLUMN month INTEGER")
    con.execute("UPDATE p SET year = year(hour), month = month(hour)")
    variants = {
        "zone_sorted_default_rg": ("SELECT * EXCLUDE (year, month) FROM p ORDER BY zone, hour", "", "file"),
        "zone_sorted_rg16k": ("SELECT * EXCLUDE (year, month) FROM p ORDER BY zone, hour", ", ROW_GROUP_SIZE 16384", "file"),
        "hour_sorted_default_rg": ("SELECT * EXCLUDE (year, month) FROM p ORDER BY hour, zone", "", "file"),
        "hive_year_month": ("SELECT * FROM p ORDER BY hour, zone", ", PARTITION_BY (year, month)", "dir"),
    }  # fmt: skip
    out: dict[str, Any] = {}
    for name, (select, opts, kind) in variants.items():
        target = tmp / (name + (".parquet" if kind == "file" else ""))
        t = time.perf_counter()
        con.execute(f"COPY ({select}) TO '{target.as_posix()}' (FORMAT parquet{opts})")
        write_s = time.perf_counter() - t
        src = (f"read_parquet('{target.as_posix()}')" if kind == "file"
               else f"read_parquet('{target.as_posix()}/**/*.parquet', hive_partitioning = true)")  # fmt: skip
        q: dict[str, Any] = {}
        for qn, sql in LAYOUT_QUERIES.items():
            sql_v = sql.format(src=src)
            if kind == "dir":  # partition columns let the planner skip whole directories
                sql_v = sql_v.replace(
                    "hour >= '2025-06-01' AND hour < '2025-07-01'",
                    "year = 2025 AND month = 6 AND hour >= '2025-06-01' AND hour < '2025-07-01'",
                )
                sql_v = sql_v.replace("hour >= '2025-06-15' AND hour < '2025-06-16'",
                                      "year = 2025 AND month = 6 AND hour >= '2025-06-15' AND hour < '2025-06-16'")  # fmt: skip
            times = []
            for _ in range(10):
                t = time.perf_counter()
                con.execute(sql_v).fetchall()
                times.append((time.perf_counter() - t) * 1000)
            q[qn] = pct(times)
        files = 1 if kind == "file" else len(list(target.rglob("*.parquet")))
        size = target.stat().st_size if kind == "file" else _dir_bytes(target)
        out[name] = {"bytes": size, "files": files, "write_seconds": write_s, "queries_ms": q}
    return out


# ---------------------------------------------------------------- E3: predicate pushdown


def case_pushdown(arg: dict[str, Any]) -> dict[str, Any]:
    import duckdb
    import pandas as pd
    import pyarrow.dataset as ds

    from metropulse.sources import month_range

    files = [
        ROOT / "data" / "bronze" / f"fhvhv_tripdata_{m}.parquet"
        for m in month_range(*tuple(arg["months"]))
    ]
    lst = ", ".join(f"'{f.as_posix()}'" for f in files)
    con = duckdb.connect()
    con.execute("SET threads=12; SET enable_progress_bar=false")
    day = arg["day"]
    queries = {
        "pushable": f"SELECT count(*) FROM read_parquet([{lst}]) WHERE pickup_datetime >= TIMESTAMP '{day}' "
                    f"AND pickup_datetime < TIMESTAMP '{day}' + INTERVAL 1 DAY AND PULocationID = 132",
        "not_pushable": f"SELECT count(*) FROM read_parquet([{lst}]) WHERE strftime(pickup_datetime, '%Y-%m-%d') = '{day}' "
                        f"AND PULocationID::VARCHAR = '132'",
    }  # fmt: skip
    out: dict[str, Any] = {}
    for name, sql in queries.items():
        times, result = [], None
        for _ in range(5):
            t = time.perf_counter()
            result = con.execute(sql).fetchall()[0][0]
            times.append((time.perf_counter() - t) * 1000)
        plan = "\n".join(r[1] for r in con.execute("EXPLAIN " + sql).fetchall())
        out[name] = {
            "ms": pct(times),
            "count": result,
            "plan": plan,  # where the filter sits: inside the Parquet scan, or a FILTER above it
        }
    assert out["pushable"]["count"] == out["not_pushable"]["count"], "the two queries must agree"
    # Row groups whose min/max statistics rule out the day or the zone: what a scan can skip
    # without reading. Expression filters (strftime, casts) cannot use these statistics.
    import pyarrow.parquet as pq

    lo_day, hi_day = pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1)
    total = skippable = 0
    for f in files:
        meta = pq.ParquetFile(f).metadata
        names = [meta.schema.column(i).name for i in range(meta.num_columns)]
        ti, zi = names.index("pickup_datetime"), names.index("PULocationID")
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            ts, zs = rg.column(ti).statistics, rg.column(zi).statistics
            total += 1
            if (
                ts is not None
                and ts.has_min_max
                and (pd.Timestamp(ts.max) < lo_day or pd.Timestamp(ts.min) >= hi_day)
            ) or (zs is not None and zs.has_min_max and not (zs.min <= 132 <= zs.max)):
                skippable += 1
    out["row_groups"] = {"total": total, "skippable_by_statistics": skippable}
    if len(files) == 1:  # Python readers on one month
        f = files[0]
        lo = pd.Timestamp(day)
        t = time.perf_counter()
        n = ds.dataset(f).to_table(columns=["pickup_datetime"], filter=(ds.field("pickup_datetime") >= lo)
                                   & (ds.field("pickup_datetime") < lo + pd.Timedelta(days=1))
                                   & (ds.field("PULocationID") == 132)).num_rows  # fmt: skip
        out["pyarrow_dataset_filter"] = {"ms": (time.perf_counter() - t) * 1000, "count": n}
        t = time.perf_counter()
        df = pd.read_parquet(f, columns=["pickup_datetime", "PULocationID"])
        n2 = int(((df["pickup_datetime"] >= lo) & (df["pickup_datetime"] < lo + pd.Timedelta(days=1))
                  & (df["PULocationID"] == 132)).sum())  # fmt: skip
        out["pandas_read_then_filter"] = {"ms": (time.perf_counter() - t) * 1000, "count": n2}
    out["files"] = len(files)
    return out


# ---------------------------------------------------------------- E8: feature frame memory


def case_features(arg: dict[str, Any]) -> dict[str, Any]:
    """Phase 1 base features for the last `months` months of 2025; deep memory of the frame,
    and with its string columns as categories (numeric dtypes are not touched: ADR-0019 E8)."""
    import pandas as pd

    from metropulse.config import load_settings
    from metropulse.research import load_frames, prepare

    s = load_settings("extended")
    panel, zones = load_frames(s)
    start = pd.Timestamp("2026-01-01") - pd.DateOffset(months=arg["months"]) - pd.Timedelta(weeks=5)
    panel = panel[(panel["hour"] >= start) & (panel["hour"] < pd.Timestamp("2026-01-01"))]
    t = time.perf_counter()
    df = prepare(panel, zones, s)
    secs = time.perf_counter() - t
    obj = [c for c in df.columns if df[c].dtype == object]
    before = df.memory_usage(deep=True).sum()
    cat = df.assign(**{c: df[c].astype("category") for c in obj})
    after = cat.memory_usage(deep=True).sum()
    return {"months": arg["months"], "rows": len(df), "build_seconds": secs, "frame_mb": before / 2**20,
            "frame_mb_strings_as_category": after / 2**20, "string_columns": obj}  # fmt: skip


# ---------------------------------------------------------------- E9: LightGBM threads


def case_lgb_threads(arg: dict[str, Any]) -> dict[str, Any]:
    """The ADR-0011 training case (1 M rows, fixed rounds, deterministic) with only
    num_threads changed."""
    import lightgbm as lgb
    from run import TRAIN_ROUNDS, _features

    from metropulse.features import CATEGORICAL

    df, feats, info = _features(12)
    sample = df.sample(n=min(1_000_000, len(df)), random_state=0)
    params = {**info.pop("params"), "verbosity": -1, "seed": 0, "deterministic": True,
              "force_row_wise": True, "num_threads": arg["threads"]}  # fmt: skip
    ds = lgb.Dataset(
        sample[feats], sample["target"], categorical_feature=[c for c in CATEGORICAL if c in feats]
    )
    t = time.perf_counter()
    lgb.train(params, ds, num_boost_round=TRAIN_ROUNDS)
    return {"threads": arg["threads"], "rows": len(sample), "rounds": TRAIN_ROUNDS,
            "fit_seconds": time.perf_counter() - t}  # fmt: skip


# ---------------------------------------------------------------- E9: Phase 5 worker processes


def case_phase5_jobs(arg: dict[str, Any]) -> dict[str, Any]:
    """The same three Phase 5 simulation tasks (the S=10 experiment on the stress windows),
    sequential or in `jobs` worker processes, against a scratch cache. Needs the Phase 4
    predictions and the Phase 5 OD network; reports why it skipped otherwise."""
    from metropulse import phase4, phase5
    from metropulse.config import load_settings
    from metropulse.od import od_dir

    s = load_settings("extended")
    if not (phase4.work_dir(s) / "point_2025-01.parquet").exists():
        return {"skipped": "Phase 4 predictions missing (run phase4 --stage predict)"}
    if not (od_dir(s) / "od_pairs.parquet").exists():
        return {"skipped": "Phase 5 OD network missing (run phase5 --stage od)"}
    os.environ["METROPULSE_PHASE5_SIM_DIR"] = tempfile.mkdtemp(
        dir=ROOT / "data"
    )  # inherited by workers
    only = [("S=10", w) for w in phase5.STRESS_WINDOWS]
    t = time.perf_counter()
    res = phase5.run_simulations(s, arg["jobs"], only)
    return {"jobs": arg["jobs"], "tasks": res["ran"], "seconds": time.perf_counter() - t,
            "note": "peak memory is the parent process only; workers are separate processes"}  # fmt: skip


# ---------------------------------------------------------------- E11: PySpark local mode


def case_spark(arg: dict[str, Any]) -> dict[str, Any]:
    """Zone-hour trip counts for valid pickups, Spark local[n] vs DuckDB, same files."""
    import duckdb
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    from metropulse.sources import month_range

    files = [
        ROOT / "data" / "bronze" / f"fhvhv_tripdata_{m}.parquet"
        for m in month_range(*tuple(arg["months"]))
    ]
    t = time.perf_counter()
    spark = (SparkSession.builder.master(f"local[{arg['threads']}]").appName("metropulse-phase7")
             .config("spark.driver.memory", arg.get("driver_memory", "16g"))
             .config("spark.sql.shuffle.partitions", str(arg["threads"] * 2))
             .config("spark.sql.session.timeZone", "UTC").config("spark.sql.execution.arrow.pyspark.enabled", "true").getOrCreate())  # fmt: skip
    startup = time.perf_counter() - t
    jvm_pid = int(spark.sparkContext._jvm.java.lang.ProcessHandle.current().pid())  # type: ignore[union-attr]
    t = time.perf_counter()
    df = spark.read.parquet(*[f.as_posix() for f in files])
    agg = (df.where(F.col("PULocationID").between(1, 263) & F.col("pickup_datetime").isNotNull())
           .groupBy(F.col("PULocationID").alias("zone"), F.date_trunc("hour", "pickup_datetime").alias("hour"))
           .count())  # fmt: skip
    rows = agg.collect()
    spark_s = time.perf_counter() - t
    agg = agg.cache()
    agg.count()  # materialised once, so the conversions below time conversion only
    spark_total, spark_groups = sum(r["count"] for r in rows), len(rows)
    arrow = {}
    for on in ("true", "false"):
        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", on)
        t = time.perf_counter()
        agg.toPandas()
        arrow[f"to_pandas_arrow_{on}_s"] = time.perf_counter() - t
    jvm_peak = _process_peak_mb(jvm_pid)
    spark.stop()
    lst = ", ".join(f"'{f.as_posix()}'" for f in files)
    con = duckdb.connect()
    con.execute(f"SET threads={arg['threads']}; SET enable_progress_bar=false")
    t = time.perf_counter()
    d = con.execute(f"""SELECT count(*) AS groups, sum(n) AS total FROM (
        SELECT PULocationID, date_trunc('hour', pickup_datetime), count(*) AS n FROM read_parquet([{lst}])
        WHERE PULocationID BETWEEN 1 AND 263 AND pickup_datetime IS NOT NULL GROUP BY ALL)""").fetchone()  # fmt: skip
    duck_s = time.perf_counter() - t
    assert d is not None
    return {"months": len(files), "threads": arg["threads"], "spark_startup_s": startup, "spark_query_s": spark_s,
            "duckdb_query_s": duck_s, "spark_groups": spark_groups, "duckdb_groups": int(d[0]),
            "spark_total": spark_total, "duckdb_total": int(d[1]), "parity": spark_groups == d[0] and spark_total == d[1],
            "jvm_peak_mb": jvm_peak, **arrow, "mode": f"local[{arg['threads']}] on one machine (not distributed)"}  # fmt: skip


# ---------------------------------------------------------------- driver


CASES = {"build": case_build, "explain": case_explain, "layout": case_layout, "pushdown": case_pushdown,
         "features": case_features,
    "phase5_jobs": case_phase5_jobs, "lgb_threads": case_lgb_threads, "spark": case_spark}  # fmt: skip


def plan(exps: list[str]) -> list[tuple[str, str, str, dict[str, Any]]]:
    jobs: list[tuple[str, str, str, dict[str, Any]]] = []
    add = jobs.append
    if "E1" in exps:
        add(("E1", "explain", "profile, 7 months", {}))
        for preserve in (True, False):
            for r in range(5):
                add(("E1", "build", f"7 months, preserve_insertion_order={preserve}",
                     {"months": PILOT, "preserve": preserve, "rep": r}))  # fmt: skip
        for preserve in (True, False):
            add(("E1", "build", f"36 months, preserve_insertion_order={preserve}",
                 {"months": MONTHS_BY_SIZE[36], "preserve": preserve}))  # fmt: skip
    if "E2" in exps:
        add(("E2", "layout", "gold panel layouts, 2023-2025", {}))
    if "E3" in exps:
        add(("E3", "pushdown", "1 month", {"months": MONTHS_BY_SIZE[1], "day": "2025-06-15"}))
        add(("E3", "pushdown", "12 months", {"months": MONTHS_BY_SIZE[12], "day": "2025-06-15"}))
    if "E4" in exps:
        for mode in ("full", "incremental_cold", "incremental_add_one", "incremental_noop"):
            for r in range(3):
                add(
                    (
                        "E4",
                        "build",
                        f"12 months, {mode}",
                        {"months": MONTHS_BY_SIZE[12], "mode": mode, "rep": r},
                    )
                )
    if "E8" in exps:
        for m in (3, 12):
            add(("E8", "features", f"features, {m} months", {"months": m}))
    if "E9" in exps:
        for th in (1, 2, 4, 8, 12, 16):
            for r in range(2):
                add(
                    (
                        "E9",
                        "build",
                        f"7 months, {th} threads",
                        {"months": PILOT, "threads": th, "rep": r},
                    )
                )
        for th in (1, 2, 4, 8, 16):
            add(("E9", "lgb_threads", f"LightGBM 1M rows, {th} threads", {"threads": th}))
    if "E9" in exps:  # after Phase 5's inputs exist; skips with a reason otherwise
        for workers in (1, 2, 4):
            add(("E9", "phase5_jobs", f"Phase 5, 3 tasks, {workers} worker(s)", {"jobs": workers}))
    if "E10" in exps:
        for size in (1, 3, 7, 12, 24, 36):
            for r in range(2 if size <= 12 else 1):
                add(
                    (
                        "E10",
                        "build",
                        f"{size} months, full",
                        {"months": MONTHS_BY_SIZE[size], "rep": r},
                    )
                )
    if "E11" in exps:  # March 2025 has the spring-forward hour: parity must hold across DST
        spark_months = [("1 month (DST)", ("2025-03", "2025-03"))]
        spark_months += [(f"{n} months", MONTHS_BY_SIZE[n]) for n in (7, 36)]
        for label, months in spark_months:
            add(("E11", "spark", f"{label}, local[12]", {"months": months, "threads": 12}))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exp", action="append", choices=["E1", "E2", "E3", "E4", "E8", "E9", "E10", "E11"]
    )
    ap.add_argument("--child", nargs=2, metavar=("CASE", "ARG_JSON"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        os.environ.setdefault("METROPULSE_LOG_LEVEL", "WARNING")
        started = time.perf_counter()
        res = CASES[args.child[0]](json.loads(args.child[1]))
        res["process_peak_rss_mb"] = peak_rss_mb()
        res["process_seconds"] = time.perf_counter() - started
        print("RESULT " + json.dumps(res, default=str))
        return 0
    out = (
        ROOT
        / "reports"
        / "generated"
        / "benchmarks"
        / ("phase7_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    )
    out.mkdir(parents=True)
    env = environment()
    env["packages"]["pyspark"] = __import__("importlib.metadata").metadata.version("pyspark")
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    results = []
    for exp, case, label, arg in plan(
        args.exp or ["E1", "E2", "E3", "E4", "E8", "E9", "E10", "E11"]
    ):
        print(f"[{datetime.now(UTC):%H:%M:%S}Z] {exp} {case}: {label}", flush=True)
        cmd = [sys.executable, str(Path(__file__)), "--child", case, json.dumps(arg)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)
        line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
        results.append({"experiment": exp, "case": case, "label": label, "arg": arg, "returncode": r.returncode,
                        "result": json.loads(line[7:]) if line else None,
                        "stderr_tail": r.stderr[-1500:] if r.returncode else ""})  # fmt: skip
        print("   ", "ok" if line else f"FAILED ({r.returncode}): {r.stderr[-400:]}", flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(out)
    return 0 if all(e["result"] for e in results) else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.exit(main())
