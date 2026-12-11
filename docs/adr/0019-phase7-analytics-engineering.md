# ADR-0019: Phase 7 large-scale analytics engineering: benchmark protocol and changes

- Status: accepted (pre-registered 2026-12-10, before any Phase 7 measurement)
- Builds on: ADR-0007 (lean DuckDB pipeline), ADR-0011 (benchmarks), ADR-0002 (superseded:
  PySpark was never implemented)

## Context
The warehouse is DuckDB SQL over monthly TLC Parquet files (`warehouse.py`); the study build
reads 715 M trips (16.4 GB) in 256 s with a 21 GB peak (docs/benchmarks.md). It rebuilds every
month on every run. Features and models run in pandas and LightGBM on one machine. Nothing
here has run on more than one machine, and Phase 7 does not change that.

## Rules
- **Keep what works.** A change is adopted only if its outputs are identical to the current
  ones (order-insensitive table fingerprints: row count and the sum of row hashes) and its
  gain exceeds run-to-run noise: the 95% interval of the paired difference over repeats
  excludes zero. Otherwise it is reported and not adopted.
- **Measured conditions.** Every number names its machine, software versions, commit, thread
  and memory settings, dataset size, number of repeats and cache state. Benchmarks run only
  when no other job is running on the machine (no pipeline stage, no test suite).
- **Process isolation.** Each case runs in a fresh child process (the ADR-0011 harness); peak
  memory is that process's peak working set. For Spark the JVM's peak working set is read
  separately (its PID through py4j) and reported next to the Python process.
- **Windows file cache.** It cannot be dropped without administrator rights. The first run of
  a case after other work is reported as "first", later runs as "warm"; no cold-cache claim.
- **Distributed execution.** Spark runs in local mode (`local[n]`) on this one machine. Results
  are labelled single-machine; nothing is claimed about clusters.
- **Holdout.** Benchmarks read only 2023–2025 bronze files; the 2026 files are not opened
  (ADR-0013).

## Experiments
| Id | Question | Design |
|---|---|---|
| E1 | DuckDB query optimisation | `EXPLAIN ANALYZE` of each warehouse statement on the 7-month pilot to find the hot operators. Candidates: `preserve_insertion_order = false`, a single aggregation pass for the data-quality counts and zone-hours, explicit spill directory. Each candidate vs the current build: 5 repeats, time and peak memory, fingerprints must match. |
| E2 | Parquet layout of the gold panel | single file (current) vs Hive partitions by year/month vs one file sorted by (zone, hour), and row-group sizes 122,880 (default) vs 16,384. Queries: one zone over a month; every zone for one day; monthly totals; full scan. Latency (10 repeats), bytes on disk, files. |
| E3 | Predicate pushdown | On bronze trip files: a filter on the raw `pickup_datetime` / `PULocationID` columns (pushable to Parquet row-group statistics) vs the same filter written as an expression DuckDB cannot push (`strftime`, a cast). DuckDB `EXPLAIN ANALYZE` scan counts and latency; pyarrow dataset filter vs pandas filter after a full read. |
| E4 | Incremental processing | A per-month build: each month's zone-hour aggregates, data-quality counts and wait sample are cached under a key of the file's size and modification time, the SQL text, the sampling settings and the DuckDB version; only months whose key changed are rebuilt, then the cheap cross-month panel join runs. Correct because trips outside their file's month are already rejected, so every per-month part depends on one file. Compared: full build vs incremental after adding one month vs a no-change rerun; outputs must be identical to the full build. |
| E5 | Reproducible SQL | Build twice; table fingerprints must be identical. Every build records the SHA-256 of each SQL statement and the DuckDB version. |
| E6 | Lineage | A registry of every artifact (path, producer function, inputs, ADR) generates docs/lineage.md; a test checks that every producer exists and every input is a registered artifact or a raw source. |
| E7 | Point-in-time feature validation | For several cut times T, features built from the panel truncated at T must equal, for every origin ≤ T, the features built from a panel two weeks longer. This is checked on the real 2023–2025 panel, for the base and graph features. Any difference fails. |
| E8 | Memory efficiency | Peak memory and size of the Phase 1 feature frame build (base, with object strings as category), and of the warehouse build with E1's settings. Numeric dtypes are not changed: they feed models, and the holdout must see the same features as development. |
| E9 | Parallelism | DuckDB threads 1, 2, 4, 8, 12, 16 on the 7-month build and a full scan; LightGBM `num_threads` 1–16 on a fixed fit; Phase 5 simulation tasks sequential vs 2 and 4 worker processes. |
| E10 | Dataset sizes | Warehouse build and scan queries at 1, 3, 7, 12, 24 and 36 months; LightGBM training at 0.25 M to 6.9 M rows and inference at batch sizes 1 to 1 M. |
| E11 | PySpark | Spark local[n] vs DuckDB on the same zone-hour aggregation of bronze files at 1, 7 and 36 months: time, Python and JVM peak memory, and parity of the result. Also Spark → pandas with and without Arrow. Spark is adopted for nothing unless it beats DuckDB on this machine. |

Metrics: throughput (rows/s, MB/s), peak memory, query latency (p50/p95, n stated), training
duration, inference latency, disk usage.

## Consequences
- The incremental build changes how the warehouse runs, so its equality to the full build is
  tested on synthetic data in CI and verified on the real 36 months before it is used.
- Benchmarks wait for an idle machine: they run after the Phase 2–6 pipeline stages.

## Amendments from code review, before any Phase 7 measurement (2026-12-10)
1. **Row order is part of "identical outputs".** With `preserve_insertion_order` off, DuckDB
   wrote an `ORDER BY` table to Parquet out of order (probe), and the order-insensitive
   fingerprint could not see it. The panel is now written by an explicit sorted query, and
   the build refuses to replace it unless the file is in (zone, hour) order.
2. **E1 profiles the real statements.** A `count(*)` wrapper let DuckDB prune the aggregates
   (a one-month data-quality "scan" took 0.03 s instead of 2.2 s). Statements are profiled
   as `CREATE TABLE ... AS`; operator time is reported as summed over threads.
3. **Spark: UTC session time zone, cached result, a DST month.** Hours are grouped on naive
   wall-clock values as in DuckDB; the aggregate is cached before timing pandas conversion
   with and without Arrow; parity is checked on March 2025 (spring-forward) as well.
4. **E9 includes Phase 5 worker processes** (1, 2, 4) on three fixed tasks against a scratch
   cache; it runs once the Phase 4 predictions and the Phase 5 network exist and reports a
   skip otherwise.
5. **Incremental part keys** also include the ingest manifest's SHA-256 of the file.
6. **Known limit of the point-in-time check (pre-existing design).** The upstream-flow graph
   weights are estimated from 2023-01..03 and used for every origin, including those months.
   The check compares features built from cut panels; it cannot see a fixed input estimated
   from later data. It affects only the earliest training rows.
