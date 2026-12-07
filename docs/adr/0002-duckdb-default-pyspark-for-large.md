# ADR-0002: DuckDB by default, PySpark only for the large profile

- Status: Superseded by ADR-0007 and ADR-0011: the PySpark path was never implemented; every profile uses DuckDB, the `engine` option and the unrun `laptop`/`large` profiles were removed.
- Date: 2026-12-05

## Context
The study period is 36 monthly Parquet files of roughly 0.5 GB each (sizes checked on the TLC server for 2023-01 and 2025-12). DuckDB processes data larger than memory on one machine. Spark adds a JVM, cluster configuration, and slower iteration, but shows scale-out skills and is the right tool past one machine.

## Decision
`compute.engine` is `duckdb` for `small` and `laptop`, `spark` for `large`. Both engines read bronze Parquet and write the same silver/gold Parquet layout. Everything after the gold zone×hour panel runs in one Python process, because that panel is small (~7M rows for three years).

## Consequences
Two implementations of bronze→gold must agree; Phase 2 adds a parity test on a shared month. Spark is an optional extra, so CI does not need Java.
