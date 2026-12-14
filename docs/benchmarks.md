# Benchmarks: measured local performance

Everything on this page was **measured on one Windows desktop**. Nothing was measured on a
cluster, in a cloud, or on any machine other than the one listed below. The last section,
*Projections*, is kept apart and labeled as projection.

- **Primary run.** `reports/generated/benchmarks/20261207T041117Z/` (`results.json`,
  `environment.json`), at commit `6b955ff` on a clean tree (`dirty: false`).
- **First run, for spread.** Where its numbers are shown in brackets, they come from
  `20261207T012806Z`. That run used an uncommitted tree and the old forecast-file layout.
- **Reproduce.** `uv run python benchmarks/run.py` (all suites, about 13-15 minutes here), or one
  suite with `--suite ingest|warehouse|train|inference|lp|api`.
- **Method.**
  - Each case runs in a fresh child process, so peak memory is per case: the peak working set
    from `GetProcessMemoryInfo` (`ru_maxrss` on Linux).
  - Ingest and warehouse cases work in a temporary data folder whose bronze files are
    hardlinks, so the real artifacts are never touched.
  - Percentiles are nearest-rank. When n is small, p99 is simply the slowest run; n is shown in
    every table.

## Phase 7 analytics-engineering benchmarks (ADR-0019)

Measured with `uv run python benchmarks/phase7.py` on the machine below with nothing else
running, at commit `987fcf5` (clean tree), 2026-12-13 UTC. All 63 cases succeeded. Raw results
and environment: `reports/generated/benchmarks/phase7_20261213T011701Z/`. Each case runs in a
fresh process; times are wall-clock seconds, memory is the case process's peak RSS. Few repeats
(n shown): median times with min–max, no confidence intervals. "Peak GB" is the highest run, not
the median.

**Run-to-run drift.** E10 repeats the same full build on the same inputs as E1 and E4, later in
the run, and took 1.6–1.7× as long (7 months: 66 s vs 39 s; 12 months: 121 s vs 75 s). The
cause was not isolated (candidates: OS file cache, thermal state). Compare timings only within
one experiment.

### E1, E9: warehouse build, 7 months (142 M trips)

| Setting | n | Median s | Range | Rows/s (M) | Peak GB |
|---|---|---|---|---|---|
| 12 threads, preserve_insertion_order=true | 5 | 39.2 | 38.5–42.1 | 3.63 | 5.7 |
| 12 threads, preserve_insertion_order=false | 5 | 38.6 | 37.8–42.3 | 3.68 | 5.7 |
| 1 thread | 2 | 111.4 | 111.2–111.5 | 1.28 | 4.7 |
| 2 threads | 2 | 69.9 | 69.4–70.4 | 2.03 | 4.7 |
| 4 threads | 2 | 51.5 | 49.5–53.4 | 2.76 | 4.8 |
| 8 threads | 2 | 38.5 | 38.3–38.7 | 3.69 | 5.3 |
| 12 threads | 2 | 36.0 | 35.8–36.1 | 3.95 | 5.7 |
| 16 threads | 2 | 41.8 | 41.2–42.3 | 3.40 | 5.4 |

- Turning off insertion order made no difference beyond run-to-run noise at 7 months. At 36
  months (one run each) it took 430 s against 456 s, with peak memory 20.9 against 20.2 GB.
- Scaling flattens after 8 threads, and 16 is slower than 12 (the CPU has 10 physical cores,
  16 logical CPUs). The configured 12 threads was the fastest setting measured.
- `EXPLAIN ANALYZE` (7 months): the zone-hour aggregate takes 12.3 s wall, dominated by the
  hash group-by (82 s summed over threads). The data-quality and wait-sample queries take about
  4 s each, dominated by projections and filters over all 142 M rows.

### E4: incremental build, 12 months (244 M trips)

| Mode | n | Median s | Range | Peak GB |
|---|---|---|---|---|
| Full rebuild | 3 | 75.3 | 74.5–78.5 | 8.7 |
| Incremental, no cached months | 3 | 70.0 | 65.4–70.7 | 1.2 |
| Incremental, one new month | 3 | 35.9 | 35.6–39.4 | 1.3 |
| Incremental, nothing changed | 3 | 31.5 | 30.8–31.6 | 1.2 |

Building month by month cuts peak memory about 7×. Adding one month takes half the time of a
full rebuild. The 31 s with nothing to rebuild was not profiled.

### E10: full build by dataset size

| Months | Trips | n | Median s | Rows/s (M) | Peak GB |
|---|---|---|---|---|---|
| 1 | 20 M | 2 | 9.9 | 2.00 | 1.1 |
| 3 | 61 M | 2 | 28.4 | 2.14 | 3.0 |
| 7 | 142 M | 2 | 66.2 | 2.15 | 5.7 |
| 12 | 244 M | 2 | 121.5 | 2.01 | 8.7 |
| 24 | 483 M | 1 | 275.8 | 1.75 | 17.5 |
| 36 | 716 M | 1 | 516.7 | 1.38 | 21.8 |

Throughput falls beyond 12 months while peak memory grows toward the 20 GB DuckDB limit (the
36-month process peaks above it). The incremental build (E4) keeps peak memory near 1.2 GB.
LightGBM training and inference by size, also listed for E10 in ADR-0019, are **not
implemented** in the harness.

### E2: gold panel layout (2023–2025), median ms over 10 runs

| Layout | MB | Files | One zone, one month | All zones, one day | Monthly totals | Full scan |
|---|---|---|---|---|---|---|
| Sorted by zone, default row groups (current) | 111.1 | 1 | 5.2 | 18.7 | 51.2 | 10.9 |
| Sorted by zone, 16k-row groups | 121.4 | 1 | 9.8 | 32.5 | 53.1 | 37.2 |
| Sorted by hour, default row groups | 67.8 | 1 | 4.8 | 3.5 | 40.6 | 11.6 |
| Hive partitions by year/month | 70.6 | 36 | 8.6 | 9.7 | 47.7 | 18.2 |

Sorting by hour makes the file 39% smaller and is faster on three of the four queries
(slightly slower on the full scan). Smaller row groups were slower everywhere. Every query is
under 0.1 s, so the layout was not changed.

### E3: predicate pushdown on bronze trips (one zone, one day), median ms over 5 runs

| Files | Pushable filter | Same filter, not pushable | Row groups skippable |
|---|---|---|---|
| 1 month | 14.9 | 63.2 | 17 of 19 |
| 12 months | 23.1 | 572.7 | 236 of 238 |

On one month, a pyarrow dataset filter took 24 ms against 266 ms for reading into pandas and
then filtering (one run each).

### E8: feature frame

| Months | Rows | Build s | Frame MB | MB with strings as categories | Peak GB |
|---|---|---|---|---|---|
| 3 | 2,395,930 | 6.7 | 826 | 217 | 2.2 |
| 12 | 7,564,669 | 16.9 | 2,602 | 685 | 4.5 |

Storing the five string columns as categories would shrink the frame 3.8×. Not changed yet.

### E9: model and simulation parallelism (one run each)

| LightGBM, 1 M rows, 200 rounds | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Fit seconds | 26.3 | 17.1 | 11.9 | 8.2 | 9.2 |

| Phase 5, 3 tasks | 1 worker | 2 | 4 |
|---|---|---|---|
| Seconds | 187.2 | 162.0 | 91.0 |

With three tasks and two workers, one task still runs alone, which limits the gain.

### E11: PySpark local[12] vs DuckDB (zone-hour aggregate)

| Months | Spark start s | Spark query s | DuckDB query s | Groups (both) | Parity | JVM peak GB | toPandas, Arrow on / off (s) |
|---|---|---|---|---|---|---|---|
| 1 (March 2025, DST) | 14.4 | 11.4 | 0.46 | 186,607 | yes | 1.6 | 0.9 / 17.8 |
| 7 | 13.5 | 25.9 | 2.88 | 1,278,955 | yes | 2.9 | 1.0 / 126.7 |
| 36 | 13.5 | 86.8 | 15.44 | 6,615,498 | yes | 5.8 | 2.9 / 629.9 |

Spark on one machine (not a cluster) produced identical groups and totals, including across the
daylight-saving hour, and its query was 5.6–25× slower than DuckDB's, before its startup cost.
This supports keeping DuckDB (ADR-0007); it says nothing about Spark on a cluster.

## Environment

| | |
|---|---|
| CPU | 13th Gen Intel Core i5-13400F (16 logical CPUs) |
| RAM | 31.8 GB |
| OS | Windows 11 (10.0.26300); local NVMe SSDs |
| Python | 3.12.1 |
| Packages | duckdb 1.5.6, pyarrow 26.0.1, pandas 2.3.3, numpy 2.5.5, lightgbm 4.7.0, ortools 9.15.6755, fastapi 0.165.2, uvicorn 0.55.0, httpx 0.29.0, pydantic 2.14.4, statsmodels 0.15.0 |
| Code | commit `6b955ff`, clean tree |
| Date | 2026-12-07 (UTC) |

## Ingest: re-verifying cached source files

`ingest` on all 36 cached monthly files: SHA-256 of each file plus the schema contract, no
download.

| Files | Bytes | Trip rows | Seconds | MB/s | Peak memory |
|---|---|---|---|---|---|
| 36 | 17.56 GB | 715,550,152 | 14.9 [14.2] | 1,125 [1,183] | 72 MB |

- **Warm cache.** The files had been read shortly before, so they were in the operating
  system's file cache. This measures hashing and footer parsing, not disk speed; a cold-cache
  run would be slower.
- **Row count in the first run.** Its raw output shows 715,550,417 rows because it also counted
  the 265 rows of the zone lookup CSV. The script was fixed before the primary run.

## Warehouse: bronze to gold (DuckDB)

Full `warehouse.build`: data-quality accounting, the zone × hour panel, the wait sample, the
contract checks, Parquet output. Each profile uses its own `compute` settings.

| Data | Input trips | Bronze | Threads / DuckDB memory limit | Seconds per run [first run] | Trips/s | Peak memory |
|---|---|---|---|---|---|---|
| 1 month, 1% hash sample (`small`) | 185,216 | 0.44 GB | 2 / 2 GB | 10.7, 10.5, 10.5 [10.5, 10.4, 10.7] | 0.02 M | 0.17 GB |
| 1 month, full (2024-08) | 19,128,392 | 0.43 GB | 12 / 16 GB | 4.6, 4.5, 4.5 [4.6, 4.5, 4.5] | 4.2 M | 1.06 GB |
| 7 months, full (`pilot`) | 139,167,973 | 3.13 GB | 12 / 16 GB | 24.6, 24.0 [25.1, 24.7] | 5.7 M | 5.7 GB |
| 36 months, full (`study`) | 715,550,152 | 16.35 GB | 12 / 20 GB | 255.9 [268.9] | 2.8 M | 21.3 GB [22.8] |

- **The 1% sample is slower than a full month.** It runs with 2 threads, and hash sampling still
  reads every row of the file before discarding 99%. Its time measures the profile's settings,
  not the data volume.
- **Throughput is not linear in size.** It rises from 1 to 7 months, then halves at 36 months,
  where peak memory (21-23 GB of 31.8 GB) shows DuckDB at its 20 GB limit and spilling.
- **Spread.** The two 36-month runs differ by 5% (256 vs 269 s).

## Model training and inference (LightGBM)

Training rows are sampled from the 6,920,845 feature rows of the last 12 development months
(2024). Same tuned parameters as the study (Tweedie, 255 leaves), **200 boosting rounds fixed**,
15 features, no early stopping.

| Training rows | Fit seconds [first run] | Peak memory (process) |
|---|---|---|
| 62,500 | 0.6 [0.6] | 3.9 GB |
| 250,000 | 2.5 [2.3] | 3.9 GB |
| 1,000,000 | 6.9 [6.1] | 3.9 GB |
| 4,000,000 | 21.2 [18.5] | 3.9 GB |

Peak memory is dominated by building the 12-month feature frame (about 13.5 s per case), not by
the fit. Fit times differ by up to 15% between the two runs. For scale, the study's own fits on
6.6 M rows with early stopping up to 1,000 rounds took 84-138 s (`cv_timings.csv`,
`final_timings.csv`).

Inference: the 1 M-row, 200-round model; `Booster.predict` on a pandas frame, single process,
all threads.

| Batch rows | n calls | p50 ms [first run] | p95 ms | p99 ms | Rows/s at p50 |
|---|---|---|---|---|---|
| 1 | 200 | 0.26 [0.26] | 0.33 | 0.39 | 3,800 |
| 263 (one hour, every zone) | 200 | 1.82 [1.24] | 2.30 | 2.55 | 145,000 |
| 10,000 | 200 | 34.9 [34.7] | 55.5 | 59.0 | 286,000 |
| 100,000 | 20 | 343 [338] | 361 | 364 | 291,000 |
| 1,000,000 | 5 | 3,503 [3,433] | 3,585 | 3,585 | 285,000 |

## Optimization: scenario LP (OR-Tools GLOP)

Study network, first evaluation day (2024-10-07), 24 hourly LPs of the uncertainty-aware policy
per scenario count. Every solve returned `optimal`. Build + solve times per hourly LP:

| Scenarios | Variables | Constraints | p50 ms [first run] | p95 ms | max ms (n = 24) | Solve only, p50 ms | One simulated day, all 5 policies |
|---|---|---|---|---|---|---|---|
| 1 | 8,877 | 1,069 | 67 [66] | 85 | 86 | 18 | 7.1 s |
| 10 | 11,244 | 3,436 | 169 [158] | 236 | 315 | 107 | 9.7 s |
| 30 (study setting) | 16,504 | 8,696 | 483 [484] | 656 | 658 | 371 | 15.5 s |
| 100 | 34,914 | 27,106 | 2,195 [2,538] | 4,316 | 4,635 | 1,976 | 65.0 s |

Solve time grows faster than the constraint count: 3.3× more scenarios (30 → 100) cost
4.5-5.2× the median time.

## API latency (FastAPI + uvicorn, 1 worker)

Real server process on the study artifacts; the client is on the same machine (loopback, so
network latency is not included). One warm-up call per endpoint, then sequential requests.

| Request | n | p50 ms [first run] | p95 ms | p99 ms | Response size |
|---|---|---|---|---|---|
| GET /health | 300 | 1.23 [1.46] | 1.44 | 1.61 | 225 B |
| GET /zones | 200 | 1.75 [1.87] | 1.95 | 2.16 | 23.8 kB |
| GET /zones/stats | 200 | 6.22 [6.74] | 6.85 | 7.58 | 29.5 kB |
| GET /zones/161/history (7 days) | 200 | 8.02 [8.34] | 8.73 | 9.60 | 7.7 kB |
| GET /forecasts (zone 161, 1 h, 7 days) | 200 | 25.6 [89.2, old layout] | 28.2 | 29.8 | 44.7 kB |
| GET /metrics/tables/cv_overall | 200 | 2.12 [2.23] | 2.44 | 2.63 | 1.4 kB |
| POST /optimization/scenarios, repeated body (cache hit) | 20 | 1.30 [1.42] | 1.45 | 1.60 | 25.2 kB |
| POST /optimization/scenarios, new body (1 day × 2 policies solved) | 15 | 2,702 [2,990] | 2,758 | 2,758 | 25.1 kB |

8 concurrent clients × 50 requests to GET /zones: p50 11.5 ms, p95 39.0 ms, p99 44.2 ms,
363 requests/s (first run: 13.1 / 43.3 / 44.9 ms, 328 requests/s).

- **`/forecasts` layout change.** In the first run `/forecasts` took 89 ms, about 10× the other
  reads, because every row group of the forecast file spanned all zones. After the layout change
  (performance ledger below) it takes 25.6 ms in the primary run. The other endpoints are within
  10-20% of the first run, so conditions were comparable.
- **Scenario requests block the worker.** A new scenario request blocks its worker for about
  2.7-3.0 s (5.1-5.3 s during the slower session in the ledger). With one worker, concurrent
  scenario requests queue behind each other.

## Performance ledger

Every optimization attempt, kept or reverted, measured the same way before and after.

### `/forecasts`: forecast file layout (2026-12-07)

- **Bottleneck.** Profiling in-process showed that ~160 of ~165 ms per request was
  `pd.read_parquet` with zone and horizon filters. The file was 189 MB in 7 row groups of about
  1 M rows, each covering every zone, so each request decoded about 2 M rows to return 168.
- **Method.** In-process harness: FastAPI `TestClient`, 40 requests after one warm-up, zone 161
  plus zones 1, 132 and 263, horizon 1, one week; two runs each. The snapshot endpoint (every
  zone at one hour) was measured alongside, because it reads the same file differently.

| Attempt | Layout | `/forecasts` p50 (2 runs) | Snapshot p50 (2 runs) | File | Verdict |
|---|---|---|---|---|---|
| Baseline | 7 groups of ~1 M rows, no order | 169.9 / 169.1 ms | 114.2 / 109.9 ms | 189 MB | |
| 1 | Sorted (zone, horizon, time), 16,384-row groups | 42.1 / 30.0 ms | 433.7 / 432.6 ms | 257 MB | **Reverted**: snapshot ~4× slower |
| 2 | One group per (horizon, month), zones sorted inside | 126.3 / 120.3 ms | 31.7 / 30.4 ms | 236 MB | **Reverted**: `/forecasts` gain small (~27%) |
| 3 | (horizon, month, zone, time), 16,384-row groups never crossing a month | 42.2 / 52.6 ms | 54.8 / 55.9 ms | 228 MB | **Kept**: both endpoints faster, well beyond the ±5 ms spread |

- **End to end** (real uvicorn server, `benchmarks/run.py --suite api`, same harness as the
  table above). The machine was slower than in the original run: untouched endpoints such as
  `/zones/stats` took 12-13 ms instead of 6.7 ms. So the old layout was re-measured under the
  same conditions by swapping the old file back in:
  - Old layout: `/forecasts` p50 178.4 / 170.2 ms (runs `20261207T030020Z`, `20261207T030246Z`).
  - New layout: 49.7 / 50.3 ms (runs `20261207T025609Z`, `20261207T025813Z`).
  - About 3.5× faster.
- **Confirmed in the primary run** (commit `6b955ff`, normal conditions): `/forecasts` p50
  25.6 ms, against 89.2 ms with the old layout in the first full run, while untouched endpoints
  stayed within 10-20%.
- **Correctness.** The whole table and filtered reads are identical to the old file
  (`assert_frame_equal` after sorting).
- **Cost.** +21% disk (189 → 228 MB); the `serving` build is unchanged in time (~70 s).
- **Guard.** `tests/test_serving.py` checks the layout itself, not a timing:
  - a one-week, one-zone read must match at most 2 row groups;
  - a one-hour snapshot must match at most one month's groups.

  Mutation probes confirmed it fails if zones are not sorted inside a month, or if row groups
  span a whole month.
- **Not attempted.** Keeping the 6.9 M-row table in API memory (~400 MB per worker) or adding a
  cache. The remaining ~50 ms is mostly Parquet footer and row-group decoding; worth revisiting
  only if a latency budget requires it.

## Projections (not measured)

These are arithmetic from the numbers above, not tests. They are here to show what would need
testing, not to claim it.

- **More data on this machine.** The 36-month build already uses 21-23 GB of 31.8 GB. More months
  would need a lower DuckDB memory limit (more spilling, slower) or more RAM. The time is not
  predictable from the smaller runs, because throughput fell at 36 months.
- **Other machines, clusters, cloud.** Not tested. No distributed engine exists in this code
  (the PySpark path was never built; ADR-0007). Nothing here supports a throughput claim
  beyond this desktop.
- **Concurrent API load.** Only 8 client threads and 1 worker were measured. Behaviour with more
  workers, other hardware, or a real network is unknown.
- **Docker.** The image has never been built on this machine (Docker is not installed), so
  containerised performance is unmeasured.
