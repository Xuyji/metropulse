# Architecture

Batch, file-based, single repository. No services run until Phase 9.

```
TLC CloudFront (monthly Parquet)
      │  Phase 1: download + checksum + schema contract + row counts
      ▼
data/bronze/  raw monthly Parquet, untouched
      │  Phase 2: DuckDB SQL in warehouse.py (dbt and PySpark planned, not implemented)
      ▼
data/silver/  typed, cleaned trips (contracts enforced, rejects quarantined)
data/gold/    zone×hour panel (completed trips, wait-time quantiles), zone metadata
      │  Phases 3–8: Python (statsmodels / LightGBM / scikit-learn / OR-Tools), logged to MLflow
      ▼
reports/generated/actual/      backtests, calibration, anomalies, drift   (real data)
reports/generated/synthetic/   optimization what-ifs                      (simulated)
      │  Phases 9–10
      ▼
FastAPI (read-only model outputs)  →  Streamlit decision dashboard
```

## Repository layout

```
configs/              base.yaml + profiles/{small,pilot,study}.yaml
src/metropulse/
  config.py           typed, validated settings (data, compute, model splits, monitoring thresholds)
  sources.py          catalog of TLC files per profile
  ingest.py           download with retries, size + SHA-256 checks, schema contract, manifest
  warehouse.py        DuckDB silver/gold: reject/flag accounting, zone x hour panel, wait sample
  features.py         point-in-time features, federal holidays, chronological splits
  models.py           LightGBM quantile models
  intervals.py        quantile crossing, CQR calibration, coverage / width / pinball / interval score
  monitoring.py       PSI drift, residual anomalies, alerts, retraining triggers
  reliability.py      the train -> calibrate -> evaluate -> monitor run
  report.py           observability report (Markdown)
  cli.py              `metropulse config|sources|ingest|warehouse|reliability`
tests/                unit + integration (synthetic bronze in conftest.py); `network` marker
docs/                 architecture, roadmap, data limitations, data quality, reliability, monitoring, ADRs
reports/generated/actual/<profile>/   run outputs on real data (committed)
```

Added since: `evaluation.py`, `baselines.py`, `research.py`, `study.py`, `eda.py`, `charts.py`,
`tracking.py` (forecasting study, ADR-0008); `od.py`, `fleet.py`, `decision.py`, `fleet_report.py`
(simulated allocation, ADR-0009); `serving.py`, `api/`, `ui/`, `app/` (app and API, ADR-0010, docs/app.md).

Not built yet: dbt project, PySpark path, zone adjacency (ADR-0007, roadmap).

## Engine

Every profile runs on DuckDB (out-of-core, single machine). PySpark and dbt were planned
(ADR-0002, ADR-0003) and are **not implemented** (ADR-0007); there is no `compute.engine` option.
The zone×hour gold panel is small (263 zones × 26,304 hours = 6,917,952 rows for three years), so
all modeling runs in a single Python process. Measured runtimes and memory: docs/benchmarks.md.
