# ADR-0003: Parquet bronze/silver/gold, transformations in dbt-duckdb

- Status: Superseded in part by ADR-0007: transformations are DuckDB SQL in `warehouse.py`; dbt was not implemented and its extra was removed.
- Date: 2026-12-05

## Context
TLC publishes Parquet. Transformations need tests, lineage, and documentation that reviewers can read as SQL.

## Decision
Keep raw files unchanged in `data/bronze/`. Build silver (clean trips) and gold (zone×hour panel, wait-time quantiles) with dbt on DuckDB, with dbt tests as the data-quality contract. The large profile reproduces the same models in PySpark (ADR-0002). No database server; DuckDB files and Parquet are the storage.

## Consequences
SQL logic is testable and documented by dbt. The PySpark path duplicates some SQL; parity tests keep them aligned.
