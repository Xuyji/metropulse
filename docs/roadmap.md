# Implementation roadmap

> **Historical plan (2026-12-06).** Current status, gap analysis and roadmap:
> [status.md](status.md). The phase numbers below are the original project's, not Phases 1–11.

Each phase ends only when every acceptance criterion is met with evidence (a command and the
artifact it produced). Phases run on `small` first, then `pilot`/`study`. Phases 9–10 are
gated on 3–8.

## Phase 0: Scaffolding ✅

- [x] `pyproject.toml` with ranges, `uv.lock` resolving every extra on Python 3.12
- [x] Typed, validated, layered config with `small` / `pilot` / `study` profiles (`laptop` and `large` were defined but never run, and removed)
- [x] `metropulse config` and `metropulse sources` CLI
- [x] ruff, mypy `--strict`, pytest (offline + `network` marker) pass
- [x] CI (GitHub Actions) runs ruff, mypy and offline tests on every push and pull request
- [x] CLAUDE.md, README outline, architecture, data limitations, ADRs 0001–0006

## Status (2026-12-06)

All on DuckDB (ADR-0007), run on real data: `pilot` (139M trips) and `study` (715.6M trips, 2023-2025).
- Phase 1 ingestion: **Done** (36 files for `study`).
- Phase 2 silver/gold: **Partial** - DuckDB SQL with reject/flag accounting; no dbt, no PySpark, no parity test.
- Phase 3 features, baselines, rolling-origin harness: **Done** (ADR-0008; seasonal naive, 4-week median, Poisson/NB GLMs).
- Phase 4 forecasting: **Done** - tuned LightGBM, block-bootstrap comparisons, bottom-up hierarchy, SHAP, ablation;
  quantile/CQR intervals on `pilot`; residual-quantile band on `study` (observed 2025 coverage 79.3%).
- Phase 5 wait-time quantiles: **Done** on `pilot`.
- Phase 6 anomalies: **Partial** - residual candidates; no injected-anomaly validation.
- Phase 7 hypothetical allocation: **Done** (ADR-0009; SIMULATED, 5 policies, sensitivity, memo).
- Phase 8 monitoring: **Partial** - drift, alerts, triggers, MLflow tracking of research runs; no model registry.
- Phase 9 API + Docker: **Partial** - typed FastAPI with provenance on every route, integration tests, OpenAPI;
  Dockerfile/compose written but **not built** (no Docker on the development machine).
- Phase 10 app: **Done** - six Streamlit pages, every panel labeled by provenance, headless page tests (ADR-0010).
- Phase 11 report: **Partial** - docs/research_report.md and docs/decision_memo.md; no `make report` regeneration target.

## Phase 1: Ingestion and data contracts

- Download each planned month idempotently (skip if size and SHA-256 match a manifest), with retries.
- Schema contract per file: required columns, dtypes, allowed schema evolution (e.g. 2025 fee column) recorded explicitly.
- Manifest `data/bronze/_manifest.json`: URL, bytes, SHA-256, row count, schema hash, download time.

**Acceptance:** `small` ingests in CI; `pilot` and `study` row counts are **measured** and recorded
in the manifest; the ≥100M target is confirmed or reported as missed with the real number; a
corrupted or truncated file fails loudly; tests cover the contract and idempotency.

## Phase 2: Transformation and data quality (DuckDB SQL; dbt and PySpark dropped, ADR-0007)

- Staging → silver trips: typed timestamps (America/New_York, DST handled), invalid rows quarantined with reason codes.
- Gold: complete zone×hour panel (zero-filled), wait-time quantiles per zone×hour, zone lookup join.
- dbt tests: not-null, accepted ranges, uniqueness of (zone, hour), referential integrity to zone lookup.

**Acceptance:** `dbt build` passes on `small`; DuckDB and PySpark produce identical gold
aggregates on the same month (tested); `compute.memory_limit` ("8GB") is converted to
Spark's format ("8g") in one place; quarantine rate per month reported; DST-transition hours tested.

## Phase 3: Exploratory analysis, baselines, evaluation harness

- Leakage-safe feature builder (lags ≥ forecast horizon, calendar, holidays known in advance).
- Rolling-origin backtest harness with fixed forecast origins, horizons (1h, 24h, 168h) and an embargo gap.
- Baselines: seasonal naive (same hour last week), seasonal mean, statsmodels ETS / SARIMAX on aggregated series.
- Metrics: MAE, RMSE, WAPE, MASE; for distributions: pinball loss, CRPS, interval coverage and width.

**Acceptance:** a test proves no feature row uses data at or after its timestamp; the harness
reproduces identical scores from the same seed and config; baseline scores logged to MLflow and
written to `reports/generated/actual/`.

## Phase 4: Probabilistic demand forecasting

- Global LightGBM across zones, quantile objectives (e.g. P10/P50/P90), monotone quantile fix.
- Split-conformal calibration on a held-out calibration window that precedes the test window.
- Hierarchical consistency check (zone sums vs borough/city) reported, not assumed.

**Acceptance:** beats the best Phase 3 baseline on WAPE and pinball loss across rolling origins,
with a paired significance test (Diebold–Mariano or block bootstrap) and the effect size reported
either way; empirical 80% interval coverage within ±3 points of nominal on the final test year,
broken down by borough and hour-of-day; 2025 congestion-pricing break analyzed explicitly.

## Phase 5: Wait-time distribution modeling

- Target: `pickup_datetime − request_datetime` per trip; model conditional quantiles by zone, hour, calendar.
- Compare empirical quantile baseline, LightGBM quantile, and a parametric (log-normal / gamma) fit.

**Acceptance:** calibration (PIT histogram / quantile coverage) reported on a held-out future
period; explicit statement that the distribution is conditional on completion (censoring).

## Phase 6: Spatiotemporal anomaly detection

- Residual-based detection from Phase 4 forecast intervals; spatial neighbor context via zone adjacency.
- Detector validated on **synthetic injected anomalies** (labeled synthetic) for precision/recall,
  then applied to real data, with flagged events listed alongside any public explanation found.

**Acceptance:** injected-anomaly recall/precision reported as synthetic; real findings reported
as candidates, never as confirmed incidents without an external source.

## Phase 7: Hypothetical resource allocation (OR-Tools)

- Allocate an *assumed* fleet across zones per hour to maximize expected served demand (from
  forecast quantiles) under constraints: fleet size, repositioning cost/time, per-zone caps.
- Robust variant using forecast quantiles; compare against proportional and naive allocations.

**Acceptance:** model formulation documented; solver optimality/gap reported; all outputs written
under `synthetic/` with the assumptions attached; sensitivity to assumed supply shown; no claim
of real-world impact.

## Phase 8: Monitoring

- Data-quality report per month (volumes, nulls, contract violations, quarantine rate).
- Drift: feature distribution (PSI / KS) and performance drift by replaying the forecaster month by month 2023→2025.
- MLflow model registry with versioned models and the data window each was trained on.

**Acceptance:** replay shows when performance degrades and whether retraining recovers it,
with numbers; alerts thresholds justified from the 2023 baseline period.

## Phase 9: Serving (FastAPI) and Docker

- Read-only API over registered model outputs (forecasts, intervals, anomalies, scenarios).
- Dockerfile + compose for local use; contract tests for every endpoint.

**Acceptance:** container builds and the API test suite passes against it; responses carry
`provenance: actual|synthetic` and model version.

## Phase 10: Executive decision dashboard (Streamlit)

- Forecast with intervals by zone, map of anomalies, scenario explorer (labeled synthetic), monitoring view.

**Acceptance:** every figure traces to an API response or generated artifact; synthetic content
visually distinct; limitations panel visible on every page.

## Phase 11: Technical research report

- Methods, data, evaluation design, results with uncertainty, negative results, limitations,
  reproduction instructions.

**Acceptance:** every number in the report is regenerated by `make report` from a clean clone
plus downloaded data; a reviewer checklist (leakage, provenance, limitations) is completed.
