# Architecture

Batch, file-based, single repository, single machine. DuckDB does the heavy SQL over Parquet;
Python does modelling, statistics and optimisation; every result is a file under
`reports/generated/`, read by a FastAPI service, a Streamlit app and a static page. Decisions are
recorded as ADRs in [adr/](adr/); data lineage, generated from a registry, is in
[lineage.md](lineage.md).

## Data flow

```mermaid
flowchart LR
  TLC[(NYC TLC monthly Parquet<br/>715.5 M trips 2023-2025)] -->|ingest: size + SHA-256,<br/>schema contract, manifest| B[bronze/]
  EXT[(NOAA, Open-Meteo, MTA,<br/>ESPN, BTS, NYC permits)] -->|phase2 fetch:<br/>available_at per row| BX[bronze/external/]
  B -->|warehouse: DuckDB,<br/>reject + flag accounting,<br/>incremental per month| G[gold/: zone x hour panel<br/>6.9 M rows, wait sample]
  G --> R[research + Phase 1<br/>forecasting]
  BX --> P2[Phase 2<br/>external data]
  G --> P3[Phase 3<br/>policy analysis]
  R --> P4[Phase 4<br/>intervals, anomalies]
  P4 --> P5[Phase 5<br/>allocation SIMULATED]
  P4 --> P6[Phase 6<br/>monitoring, lifecycle]
  R & P2 & P3 & P4 & P5 & P6 --> REP[reports/generated/<br/>actual/ and synthetic/]
  REP --> API[FastAPI read API]
  API --> APP[Streamlit app, 8 pages]
  REP --> SITE[Static site<br/>GitHub Pages]
```

## Protecting the unseen period

```mermaid
flowchart TB
  D[Development data 2023-2025] --> C1[Phase 1 model + cadence]
  D --> C2[Phase 2 external groups]
  D --> C4[Phase 4 interval method]
  D --> C5[Phase 5 policy]
  D --> C6[Phase 6 thresholds]
  C1 & C2 & C4 & C5 & C6 --> F{phase9 freeze:<br/>clean tree, decision hashes,<br/>src tree hash, saved model}
  F -->|refuses if anything changed| H[phase1 holdout:<br/>2026-01..10 scored once,<br/>start marker written first]
  H --> A[phase9 analyse, policy,<br/>monitor: rerun only<br/>with a recorded incident]
```

Every development frame is cut at `research.dev_end`; the 2026 files are downloaded but only the
holdout stage reads them, and it refuses to run a second time.

## Serving

```mermaid
flowchart LR
  subgraph container [Docker image, non-root]
    API2[uvicorn: metropulse.api.main] --- APP2[streamlit: app/main.py]
  end
  VOL[(data/ and reports/<br/>mounted read-only)] --> API2
  APP2 -->|HTTP, or in-process<br/>when no API URL| API2
  U[Browser] --> APP2
  U2[Browser] --> PAGES[GitHub Pages:<br/>site/index.html, docs]
```

- **API:** read-only; serves whitelisted result tables with their provenance class (historical
  observation, forecast, evaluation, simulated) and the command that rebuilds each one.
- **App:** Executive Overview, Geospatial Intelligence, Forecasting Lab, Decision Optimizer,
  Policy Analysis, ML Observability, Research & Methodology, Reproducibility.
- **Static site:** one HTML file built from committed results, inline SVG, no scripts from
  other domains; published by the Jekyll Pages workflow with the docs.

## Modules (`src/metropulse/`)

| Area | Modules |
|---|---|
| Configuration, provenance | `config.py`, `ops.py` (logs, run metadata, atomic writes), `provenance.py`, `lineage.py`, `reproduce.py`, `tracking.py` (MLflow) |
| Data | `sources.py`, `ingest.py`, `contracts.py`, `warehouse.py`, `data_quality.py`, `external.py`, `pit.py` |
| Features and models | `features.py`, `graph.py`, `baselines.py`, `boosters.py`, `models.py`, `hierarchy.py` |
| Evaluation | `evaluation.py` (folds, block bootstrap, comparisons), `research.py`, `study.py`, `experiments.py` |
| Phases | `phase1.py`, `phase2.py`, `policy.py` + `policy_analysis.py` + `policy_report.py` + `causal.py` (Phase 3), `phase4.py` + `phase4_analysis.py` + `probabilistic.py` + `intervals.py`, `phase5.py` + `phase5_analysis.py` + `allocation.py` + `od.py` + `fleet.py` + `decision.py`, `phase6.py` + `drift.py` + `lifecycle.py` + `registry.py` + `monitoring.py`, `phase9.py` |
| Presentation | `serving.py`, `api/`, `ui/`, `site.py`, `charts.py`, `report.py`, `fleet_report.py`, `eda.py`; app pages in `app/views/` |

## Engines

DuckDB is the engine for every profile. PySpark 4.3 is an optional extra used only in the Phase 7
benchmark (`benchmarks/phase7.py`), in local mode on this one machine, to compare with DuckDB on
the same aggregation; no result depends on it and no distributed execution is claimed (ADR-0019).
The zone × hour panel is small (6.9 M rows), so modelling runs in one Python process. Measured
timings: [benchmarks.md](benchmarks.md).

## Quality gates

- **CI** (`.github/workflows/ci.yml`): lock check, ruff, ruff format, strict mypy over src,
  tests and app, the test suite; a dependency vulnerability audit and a secret scan; a Docker
  build that must answer `/health`.
- **Tests:** unit, statistical (planted effects recovered, false-alert rates simulated),
  end-to-end on synthetic data for every phase, headless rendering of every app page, and checks
  that hand-written README numbers match the result files.
