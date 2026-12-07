# CLAUDE.md: MetroPulse

Permanent instructions for anyone (human or AI) working on this repository. Read this file,
then `docs/roadmap.md` (current phase and its acceptance criteria), before changing anything.

## What this project is

A research-grade data science platform built on **public NYC TLC High Volume For-Hire Vehicle
(HVFHV) trip records, 2023-01 to 2025-12**. It forecasts hourly completed trips per taxi zone,
models pickup wait-time distributions, quantifies uncertainty, detects anomalies, runs
**hypothetical** resource-allocation optimization, monitors drift, and reports the results honestly.
It is a portfolio project. It is **not** deployed in production and must never say it is.

## Non-negotiable rules

1. **Never fabricate.** No invented row counts, metrics, benchmarks, timings, or business impact.
   Every number in a README, report, or dashboard is produced by code in this repo from real data
   and can be regenerated with a `make` target. If a number has not been measured, write "not yet measured".
2. **Actual vs synthetic results stay separate** (ADR-0006). Anything produced by simulation
   (optimization what-ifs, synthetic supply, injected anomalies for detector tests) is labeled
   `synthetic` in its file path, its metadata, and every chart or table that shows it.
3. **No temporal leakage** (ADR-0004). Splits are chronological only. Features at time *t* use data
   available strictly before *t*. Scalers, encoders, zone statistics, and conformal calibration
   sets are fit on training windows only. Random K-fold on time series is forbidden.
4. **Say what the data cannot measure.** `docs/data_limitations.md` is the source of truth. Most
   importantly, the data contains **completed trips only**, so "demand" means completed-trip volume
   (a censored lower bound on true demand), never true demand.
5. **Science before interface.** Phases 9-10 (API, dashboard) start only after the modeling phases
   meet their acceptance criteria. No decorative UI over unvalidated models.
6. **Small before large.** Every pipeline step must run on the `small` profile in CI before it
   is run on `pilot` or `study`. Do not add a profile that is not run.
7. **No production claims.** "Deployable", "containerized", "served locally" are fine when true.
   "In production", "used by", "saved $X" are not.

## Engineering standards

- Python 3.12, `src/` layout, type hints everywhere, `mypy --strict` clean, `ruff` clean.
- Configuration lives in `configs/` (base + profile overlay), validated by `metropulse.config.Settings`
  (`extra="forbid"`; unknown keys are errors). No hard-coded paths, dates, or URLs in code.
- Dependencies: ranges in `pyproject.toml`, exact pins in `uv.lock`. Heavy stacks (ml, tracking, opt,
  api, app, geo) are extras, installed only from the phase that uses them.
- Add a dependency only when the standard library or an existing dependency cannot do the job.
- Every new module ships with pytest tests. Tests that hit the internet are marked `network`.
- Seeds come from `Settings.seed`. Every reliability run writes `summary.json` with a model-version
  hash, config, data-file SHA-256s, splits and row counts. Research runs are tracked in MLflow
  (ADR-0008); the final-test stage (`--stage final`) is run once, after development is frozen.
- Keep the architecture flat. A new package, service, or tool needs an ADR in `docs/adr/`.
- Artifacts are written through `metropulse.ops` (`write_json`, `atomic_path`, `atomic_dir`): a
  failed step never leaves a partial file. Every run record carries `run_metadata` (commit, config hash).
- Gold tables have contracts (`metropulse.contracts`): the warehouse checks before publishing,
  every reader checks before reading. Change the contract and the warehouse together.
- Logs are JSON lines on stderr (`metropulse.ops.log`); never log query strings or file contents.

## Commands

```bash
uv sync --extra ml                         # core + dev + ML stack (needed by tests)
make check                                 # ruff + mypy + offline tests  (or run the uv commands below)
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -m "not network"             # offline suite
uv run pytest                              # includes upstream TLC URL check
uv run metropulse --profile study config   # resolved config
uv run metropulse --profile study sources  # files the profile needs
uv run metropulse --profile pilot ingest   # download + verify (~3.5 GB for pilot)
uv run metropulse --profile pilot warehouse    # DuckDB silver/gold + data-quality counts
uv run metropulse --profile pilot reliability  # models, calibration, monitoring, report
uv sync --extra ml --extra tracking         # research runs log to MLflow (SQLite, data/mlflow/)
uv run metropulse --profile study research  # forecasting study; --stage eda|tune|cv|ablation|final|persistence|report
                                            # (--stage compare: rebuild comparison tables from cached predictions)
uv run metropulse --profile study fleet     # SIMULATED fleet policies + sensitivity
uv run metropulse --profile study serving   # app artifacts (data/serving/study)
uv run uvicorn metropulse.api.main:app      # API (docs at /docs); app: uv run streamlit run app/main.py
uv run metropulse --profile pilot reliability --track   # also log to MLflow (fleet takes --track too)
uv run python benchmarks/run.py             # local benchmarks (docs/benchmarks.md); --suite api|lp|...
make scan                                   # pip-audit + detect-secrets (as CI's `scan` job)
```

`make` is optional (it is not installed on every Windows machine); every target is a plain `uv run` command.

## Definition of done for a phase

All acceptance criteria in `docs/roadmap.md` are met and checked off with evidence (command +
output location). `make check` passes. Docs, ADRs, and `docs/data_limitations.md` are updated.
Results in the README are copied from generated artifacts, never typed by hand.
