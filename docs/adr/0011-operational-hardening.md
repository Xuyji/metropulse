# ADR-0011: Operational hardening on one machine: atomic artifacts, contracts, logs, benchmarks

- Status: Accepted
- Date: 2026-12-06

## Context
The pipeline wrote artifacts in place. An interrupted run could leave a half-written Parquet file
or a serving directory with new and old files mixed. The API would then serve it silently. Gold
tables had no checked interface: consumers trusted whatever schema the warehouse produced. Run
records could not be traced to a commit or config, and there were no measured performance numbers.

## Decision
- `metropulse.ops`:
  - `atomic_path` (temp file, then rename) is used for every JSON run record, the warehouse
    database and each gold Parquet file.
  - `atomic_dir` (build a sibling directory, then swap) is used for `data/serving/<profile>/`.
  - `log` writes JSON lines to stderr: pipeline steps and one line per API request, with method,
    path, status and ms. It never logs the query string.
  - `run_metadata` (package version, git commit and dirty flag, config SHA-256, Python, platform)
    goes into every run record.
- `metropulse.contracts`: a schema and row-validity rules for `panel`, `wait_sample` and `zones`,
  evaluated by DuckDB on the Parquet file without loading it.
  - The warehouse also checks completeness (263 zones × every hour) before publishing.
  - Readers check schema and validity.
- MLflow (SQLite backend) is used for research runs; reliability and fleet runs log to it with
  `--track`. Fleet runs are tagged `provenance=simulated`.
- `benchmarks/run.py`: one child process per case (so peak memory is per case), on the real
  cached data, writing raw JSON. `docs/benchmarks.md` reports only what it measured.
- CI:
  - lockfile check, ruff, mypy, tests (with the tracking extra);
  - pip-audit on the locked runtime dependencies;
    - Two advisories are ignored by id since 2026-12-22; neither had a fixed release that day:
      - `GHSA-fhjh-xqqj-cjf5` (LightGBM 4.7.0) needs a crafted model file. This project trains its
        own models, and the one it loads back must match a recorded SHA-256.
      - `GHSA-rr9w-vmjp-9cg9` (Pillow 13.0.0) needs `ImageMath` on a crafted image. `ImageMath` is
        not used here.
      - Remove each exception once a fixed release is locked. Any other advisory still fails CI.
  - detect-secrets on tracked files;
  - a Docker image build plus a `/health` smoke test.
- The `laptop` and `large` profiles were removed: never run, and `large` duplicated `study` while
  implying a scale-out path that does not exist.

## Consequences
- Re-running a step is idempotent: same inputs give identical gold tables (tested).
- A failed step keeps the previous artifacts (tested by injecting a crash mid-build).
- The swap is not one atomic operation across several files: the warehouse renames its files one
  after another, and `atomic_dir` renames twice. A crash in the few milliseconds between renames
  can leave a mix, which the readers' contract checks would then catch.
- detect-secrets runs without its hex-entropy detector, because every report carries SHA-256
  provenance hashes by design. The other 26 detectors stay on.
- Docker and the CI workflow are untested on the development machine (no Docker installed);
  CI is their first real run.
- Benchmarks measure one Windows desktop. Nothing here supports a claim about distributed or
  cloud throughput.
