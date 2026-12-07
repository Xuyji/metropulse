# ADR-0007: Lean DuckDB pipeline first; Spark and dbt deferred

- Status: Accepted
- Date: 2026-12-05
- Amends: ADR-0002, ADR-0003 (sequencing only)

## Context
The reliability work (quantile models, conformal calibration, drift, alerting) needs a real
zone x hour panel. The full ingestion design (PySpark, dbt bronze/silver/gold, benchmarks for
every profile) is a phase of its own. Building models on synthetic data first would produce no
real results, which this project does not report.

## Decision
- Ingestion (`ingest.py`) and the silver/gold layer (`warehouse.py`) run on DuckDB only, as
  plain SQL inside Python. dbt and the PySpark path from ADR-0002/0003 are deferred, not dropped.
- A `pilot` profile (2024-08..2025-02, 7 files, ~139M trips) is the first full-size real run.
  It spans the 2025-01-05 congestion-pricing start, a real distribution shift for monitoring.
- Zone adjacency (needs the taxi-zone shapefile) is deferred; no neighbor features yet.
- MLflow is not wired in yet (it sits in its own `tracking` extra so CI does not install it). Each run writes a model-version hash, data checksums and all
  metrics to `reports/generated/actual/<profile>/reliability/summary.json`.

## Consequences
One engine, fewer moving parts, and real results sooner. The SQL in `warehouse.py` is the spec
the later dbt models must reproduce (a parity test is part of that future phase).
