# MetroPulse: forecasting and simulated fleet allocation on NYC ride-hail trips

> **Status.** A portfolio research project on public NYC TLC High Volume For-Hire Vehicle
> (HVFHV) records, 2023-01 to 2025-12: 715,550,152 trips. Every result is a **historical
> replay** of data published after the fact. Fleet-allocation results are **simulated**.
> Nothing is deployed in production, there is no operator partner, and no business impact is
> claimed. Performance numbers come from one Windows desktop (docs/benchmarks.md).

## Executive summary

- **Forecasting (actual data, test year 2025 scored once).** A tuned LightGBM forecasting hourly
  completed trips per taxi zone has 10.3% WAPE at 1 h and 12.1% at 6 h and 24 h. That is 0.670 of
  the seasonal-naive absolute error (95% block-bootstrap interval 0.630-0.709) and 0.796 of a
  4-week-median baseline's. It holds under a multiple-comparison correction.
- **Negative results kept.**
  - Poisson and negative binomial GLMs barely beat the 4-week median, and not significantly
    after the correction.
  - The uncertainty-aware (scenario) LP did not reduce simulated unmet demand.
  - Holidays, not the January 2025 congestion-pricing launch, are where forecasts degrade.
- **Uncertainty.** An 80% band built from development-period residuals covered 79.3% of 2025
  outcomes. In the separate `pilot` reliability run, conformalized quantile regression lifted
  coverage from 0.731 to 0.806-0.811, but coverage fell to 0.655 over the 2024 year-end holidays.
- **Simulated fleet allocation.** In 14 simulated days, a point-forecast LP left 1.7 points less
  demand unmet than a static allocation, at 26% lower repositioning cost. Fleet size dominates
  every policy choice.
- **Engineering.**
  - DuckDB warehouse with data contracts and atomic, idempotent writes.
  - 180 offline tests, ruff and `mypy --strict` clean.
  - A FastAPI service whose responses all carry a provenance label, and a six-page Streamlit app.
  - MLflow tracking, CI with dependency and secret scans, and measured local benchmarks.

## Business problem

A ride-hail operator positions vehicles before demand arrives. Two questions matter:

1. How many trips will each of NYC's 263 taxi zones generate in the next 1-24 hours, and how
   uncertain is that?
2. Does a better forecast, or one that models its own uncertainty, change where vehicles should
   wait?

Public data can answer the first only partly and the second only in simulation. The data holds
**completed trips only**, a censored lower bound on demand, and has no vehicle supply at all
(docs/data_limitations.md). So the project forecasts completed-trip volume and compares
allocation policies inside an explicitly hypothetical simulator.

## Architecture

```mermaid
flowchart LR
  TLC[(TLC monthly Parquet<br/>36 files, 17.6 GB)] -->|ingest: retries, SHA-256,<br/>schema contract| B[bronze/]
  B -->|warehouse: DuckDB SQL,<br/>reject/flag accounting| G[(gold: zone x hour panel,<br/>wait sample, zones)]
  G -->|contract check| R[research: features, rolling-origin CV,<br/>GLMs, LightGBM, block bootstrap]
  G -->|contract check| L[reliability: quantile LightGBM,<br/>CQR, drift monitoring]
  G -->|contract check| F[fleet: OR-Tools LPs,<br/>fluid simulator, SIMULATED]
  R --> S[serving: compact app artifacts]
  L --> S
  F --> S
  R -.-> M[(MLflow, SQLite)]
  L -.-> M
  F -.-> M
  S --> A[FastAPI: provenance on every response]
  A --> UI[Streamlit: 6 pages]
```

- **Storage.** Parquet and DuckDB files; no database server. Every artifact is written through
  `metropulse.ops`: under a temporary name, moved into place only on success, and stamped with
  the git commit and a config hash.
- **Code.** `src/metropulse/`: `warehouse.py`, `features.py`, `research.py`, `evaluation.py`,
  `intervals.py`, `fleet.py`, `decision.py`, `contracts.py`, `api/`, `ui/`.
- **Design records.** docs/architecture.md and 11 ADRs in docs/adr/.

## Dataset provenance

| | |
|---|---|
| Source | NYC TLC [trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), HVFHV monthly Parquet, plus the taxi-zone lookup and shapefile |
| Period | 2023-01 to 2025-12 (36 files, 17.56 GB) |
| Rows | 715,550,152 trips: Uber (HV0003) 522,242,674, Lyft (HV0005) 193,307,478 |
| Rejected | 30,719 trips with pickup zone 264/265 (unknown / outside NYC); counted per reason, not imputed |
| Integrity | TLC publishes no checksums. Byte count is checked against Content-Length, the Parquet footer must parse, a schema contract is applied per file, and the SHA-256 is recorded and re-checked on reuse |
| Panel | 263 zones × 26,304 wall-clock hours. Hours with no data are NULL, never 0. DST gap and overlap hours are labeled and excluded from modeling |
| Licence | Public data published by the NYC Taxi & Limousine Commission |

Manifest: `data/bronze/_manifest.json`. Warehouse counts: `reports/generated/actual/study/warehouse_run.json`.

## Statistical methodology

- **Target and features.**
  - Target: completed trips in zone *z* at hour *t + h*, for *h* ∈ {1, 6, 24}, forecast directly
    (one model per setup, no recursion).
  - Features use only panel values up to the origin hour *t*: lags, 24 h and 168 h rolling
    means, same hour last week and its 4-week mean, citywide volume, median wait. Calendar facts
    about the target hour (hour, weekday, federal holiday) are known in advance.
  - This is the view of **an operator with its own live completed-trip feed**. TLC publishes the
    files monthly with a delay, so a public-data-only forecaster could not compute these features
    in real time.
- **Splits (ADR-0008).**
  - Development period 2023-2024.
  - Hyperparameter search (8 random trials) on three tuning folds (origins 2024-02/04/06).
  - Model selection on three disjoint folds (2024-08/10/12). Each fold: 364-day sliding training
    window, early stopping on its last 14 days, 28-day test window.
  - **Final test: calendar 2025, scored once** after every choice was frozen. MLflow holds
    exactly one final run per model.
- **Baselines.**
  - Seasonal naive (same hour last week) and the median of the same hour over 4 weeks.
  - Poisson and NB2 GLMs on log lags and weekly Fourier terms.
  - A last-hour persistence check is also scored (`final_persistence.csv`); it is worse than
    seasonal naive at every horizon (MAE 20.5 / 62.6 / 25.4 vs 18.2).
- **Metrics.** MAE, RMSE, WAPE, bias, Poisson deviance and per-zone MASE. Results are broken
  down by horizon, borough, volume segment, hour period, stress period, and aggregation level
  (zone / borough / city).
- **Inference.**
  - Model comparisons use the ratio of summed absolute errors, with a 95% circular block
    bootstrap over days (7-day blocks, never across folds).
  - The 19 all-horizon comparisons are one family and also carry a Bonferroni simultaneous
    interval; per-horizon rows are marginal and exploratory.
- **Uncertainty.**
  - `study`: an 80% band from the tuned model's residual quantiles on the development CV folds,
    per horizon × volume segment, applied unchanged to 2025.
  - `pilot`: quantile LightGBM with conformalized quantile regression, per horizon × volume
    segment, calibrated on a later month than training. No coverage guarantee is claimed: demand
    is autocorrelated and shifts (docs/reliability.md).
- **Optimization (ADR-0009).**
  - Hourly OR-Tools GLOP LPs with vehicle conservation and repositioning travel times from
    historical origin-destination medians.
  - The optimizer's point forecast is the 4-week median; uncertainty comes from 30 joint
    whole-city error scenarios.
  - Every policy sees identical demand and scenario draws (common random numbers).
  - The oracle is a hindsight benchmark, not a policy. Days are the bootstrap unit.

## Actual measured results

### Forecast accuracy, final test 2025 (6,910,062 zone-hour forecasts)

WAPE by horizon (`reports/generated/actual/study/research/final_horizon.csv`):

| Model | 1 h | 6 h | 24 h |
|---|---|---|---|
| Seasonal naive | 17.2% | 17.2% | 17.2% |
| 4-week median | 14.5% | 14.5% | 14.5% |
| Poisson GLM | 13.2% | 14.4% | 14.1% |
| Negative binomial GLM | 13.3% | 14.5% | 14.2% |
| LightGBM, default parameters | 11.0% | 12.8% | 12.8% |
| **LightGBM, tuned (Tweedie, 255 leaves)** | **10.3%** | **12.1%** | **12.1%** |
| LightGBM tuned, refit quarterly | 10.2% | 12.0% | 12.0% |

All horizons pooled (`final_overall.csv`):

| Model | MAE (trips) | RMSE | WAPE | Bias |
|---|---|---|---|---|
| Seasonal naive | 18.17 | 38.36 | 17.2% | -0.08 |
| 4-week median | 15.31 | 32.47 | 14.5% | -0.76 |
| Poisson GLM | 14.68 | 29.29 | 13.9% | +0.08 |
| Negative binomial GLM | 14.79 | 29.72 | 14.0% | +0.84 |
| LightGBM default | 12.90 | 25.17 | 12.2% | +0.48 |
| LightGBM tuned | 12.18 | 24.43 | 11.5% | +0.17 |

### Model comparisons (ratio of summed absolute errors; < 1 = first model better)

From `final_comparisons.csv` (all horizons pooled; 15,200 block-bootstrap resamples over 365 days):

| Comparison | Ratio | 95% interval | Simultaneous (Bonferroni, 19 comparisons) |
|---|---|---|---|
| Tuned LightGBM vs seasonal naive | 0.670 | 0.630-0.709 | 0.609-0.727 |
| Tuned LightGBM vs 4-week median | 0.796 | 0.753-0.838 | 0.731-0.856 |
| Tuned LightGBM vs NB GLM | 0.823 | 0.798-0.847 | 0.784-0.858 |
| Tuned LightGBM vs default LightGBM | 0.944 | 0.932-0.955 | 0.926-0.959 |
| Poisson GLM vs 4-week median | 0.959 | 0.923-0.994 | 0.904-1.008 (not significant) |
| Quarterly refit vs frozen LightGBM | 0.991 | 0.983-0.998 | 0.979-0.9997 (borderline) |

Rolling-origin CV on 2024 gives the same ranking: tuned LightGBM vs seasonal naive 0.632
(0.567-0.716).

### Where it works and where it does not (tuned LightGBM, 2025)

| Slice | WAPE |
|---|---|
| Zones ≥ 50 trips/h (volume segment from each fold's training window) | 11.0% |
| Zones 10-50 trips/h | 17.5% |
| Zones 1-10 trips/h | 38.0% |
| Congestion-pricing launch, 2025-01-05..18 | 11.2% (seasonal naive 23.0%) |
| Thanksgiving 2025 | 17.5% |
| Year-end holidays 2025 | 18.7% |
| Aggregated bottom-up to city level, 1 h | 3.2% |

- **Error by borough:** Bronx 10.9%, Manhattan 11.1%, Brooklyn 11.4%, Queens 12.4%, Staten
  Island 17.0%.
- **Attribution:** TreeSHAP is dominated by the 4-week same-hour mean.
- **Ablation (2 folds):** removing the calendar features costs +11.5% MAE, zone identity +7.0%.

### Uncertainty

- **`study`, 80% band:** 79.3% coverage in 2025 (79.4% / 79.4% / 79.2% at 1 / 6 / 24 h), mean
  width 33.3 trips. The band over-covers in near-empty zones: 86.1% in zones under 1 trip/h.
- **`pilot`, reliability run.** Trained on Aug-Oct 2024, calibrated on Nov 2024, tested on Dec
  2024-Feb 2025 (1,136,160 zone-hours, nominal 80%):

| Intervals | Coverage | Mean width | Interval score |
|---|---|---|---|
| Quantile LightGBM, uncalibrated | 0.731 | 41.99 | 74.97 |
| CQR, one global offset | 0.806 | 44.30 | 74.72 |
| CQR per horizon × volume segment | 0.811 | 46.21 | 74.44 |

Where the intervals failed:
- Year-end holidays: 0.655.
- Airports: 0.700.
- From late January they over-cover (0.85-0.86).

Pickup wait time (601,694 test trips): coverage 0.785, rising to 0.797 with CQR per platform.

## Optimization scenario results (SIMULATED)

14 simulated days (2024-10-07..20), 263 zones and 10,413 hypothetical vehicles (enough for the
mean hour), hourly LPs. Supply, costs and capacities are assumptions; demand is historical
completed trips. Intervals are 95% bootstrap over days (`reports/generated/synthetic/study/fleet/`).

| Policy | Unmet demand | Repositioning cost / day (abstract units) | Low-volume zone service |
|---|---|---|---|
| Static historical allocation | 28.9% | 132,091 | 64.5% |
| Proportional to forecast | 26.6% | 186,580 | 63.3% |
| Point-forecast LP | 27.2% | 97,829 | 70.0% |
| Scenario LP (uncertainty-aware) | 27.2% | 90,214 | 67.0% |
| Oracle (hindsight benchmark, unattainable) | 25.5% | 99,550 | 82.1% |

- **Point LP vs static allocation:** -1.7 points unmet (paired interval -2.2 to -1.3) at 26%
  lower repositioning cost.
- **Scenario LP vs point LP:** -0.04 points unmet (-0.11 to +0.03), so no measurable gain. It
  cuts cost 7.8% but needs ~5× the solver time.
- **Fleet size dominates:** unmet demand moves from ~42% at 0.75× fleet to ~16% at 1.25×.
- **Not NYC outcomes:** these are comparisons inside a model, not wait times or savings
  (docs/decision_memo.md).

## Dashboard

Six Streamlit pages read everything through the API. Every panel names its source file and
provenance class: historical observation, forecast, evaluation metric, or simulated scenario.

| Executive overview | Forecasting lab |
|---|---|
| ![Executive overview](docs/images/overview.png) | ![Forecasting lab](docs/images/forecasting.png) |
| **Geospatial intelligence** | **Decision optimizer (simulated)** |
| ![Geospatial](docs/images/geospatial.png) | ![Decision optimizer](docs/images/optimizer.png) |
| **ML observability** | |
| ![ML observability](docs/images/observability.png) | |

## Measured local performance

From docs/benchmarks.md: one i5-13400F desktop with 32 GB RAM, at commit `951ec91`. Raw JSON is
in `reports/generated/benchmarks/20261207T041117Z/`.

- **Warehouse build:** 36 months, 715.6 M trips in 256 s (peak memory 21.3 GB); 7 months in 24 s.
- **LightGBM training:** 4 M rows × 200 rounds in 21 s.
- **Inference:** one hour of all 263 zones in 1.8 ms (p50).
- **Scenario LP:** 30 scenarios, p50 0.48 s per hourly solve.
- **API (one uvicorn worker, loopback):**
  - p50 1.2-8 ms for most reads and 26 ms for `/forecasts`; about 2.7 s for a new optimization
    request.
  - `/forecasts` was 89 ms before a file-layout change; see the performance ledger.

These numbers say nothing about clusters or cloud deployment, which were not tested.

## Reproduction

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The full study needs about 18 GB of
downloads and 32 GB of RAM.

```bash
uv sync --extra ml --extra tracking --extra opt --extra api --extra app --extra geo
uv run pytest -m "not network"                      # 180 offline tests, synthetic data
uv run metropulse --profile small ingest            # smoke run: 1 month, 1% sample
uv run metropulse --profile small warehouse
uv run metropulse --profile small reliability

uv run metropulse --profile study ingest            # 36 files, 17.6 GB
uv run metropulse --profile study warehouse         # ~4.5 min here
uv run metropulse --profile study research          # eda, tune, cv, ablation, final, persistence, report (~1.8 h here)
uv run metropulse --profile study fleet             # SIMULATED policies + sensitivity
uv run metropulse --profile pilot ingest
uv run metropulse --profile pilot warehouse
uv run metropulse --profile pilot reliability
uv run metropulse --profile study serving           # app artifacts
uv run uvicorn metropulse.api.main:app              # API, docs at /docs
uv run streamlit run app/main.py                    # app
uv run python benchmarks/run.py                     # local benchmarks
```

- **Determinism.** Seeds come from config; sampling is a deterministic hash; running the
  warehouse twice yields identical tables (tested).
- **Dependencies.** Pinned in `uv.lock`.
- **Comparison tables.** `research --stage compare` rebuilds them from cached predictions
  without refitting.
- **Containers.** `docker compose up --build` is defined, but the image has never been built
  locally (CI builds it).

## Limitations

- **Completed trips only.** True demand, unserved requests and supply are not observed. Wait
  times are conditional on completion.
- **Operator-view features.** The forecasts assume live access to completed-trip counts. The
  public files arrive monthly with a delay.
- **Two companies, uneven geography.** Uber and Lyft only. Manhattan has 38.8% of trips, Staten
  Island 1.5%. Pooled metrics are dominated by busy zones, and relative error in low-volume
  zones is high (38% WAPE at 1-10 trips/h).
- **One test year, one window per question.** The 2025 test is a single year. The reliability
  run covers three winter months; the fleet study covers 14 October days.
- **Hyperparameter search was small.** 8 random trials; some hit the 1,000-round cap.
- **The simulator is a fluid model with assumed fleet size, costs and capacities.** Unmet demand
  is lost, not queued. Its absolute numbers mean nothing outside the model.
- **Engineering scope.**
  - One machine, never deployed.
  - Docker and the CI workflow have not run yet.
  - Most research, reliability and fleet results were produced before the first commit, so
    their run records carry `commit: null`. The regenerated comparison tables (commit
    `9a09aa2`) and the benchmarks (`951ec91`) carry a commit; `run.json` records it per stage.

## Future research directions

- **A public-data forecaster:** features restricted to data actually published at forecast
  time, to measure what the operator-view assumption is worth.
- **Better forecasts in the optimizer:** feed LightGBM forecasts and its calibrated band into
  the LP instead of the 4-week median, then test whether better forecasts change allocation
  outcomes.
- **Censoring-aware demand estimation:** for example, treat volume in supply-constrained hours
  as a lower bound.
- **Hierarchical reconciliation** (MinT) across zone, borough and city instead of bottom-up sums.
- **Holiday-specific features and external covariates** that are published in advance (event
  calendars, weather forecasts), tested under the same rolling-origin protocol.
- **A longer test horizon:** repeat the final evaluation on 2026 data once published, without
  changing the model.

## Documentation

- docs/research_report.md: the forecasting study.
- docs/decision_memo.md and docs/optimization.md: the fleet simulation.
- docs/reliability.md and docs/monitoring.md: intervals and drift.
- docs/data_limitations.md and docs/data_quality.md: what the data can and cannot measure.
- docs/benchmarks.md: measured performance.
- docs/audit_report.md: an adversarial audit of this project.
- docs/verification_report.md: what was and was not verified.
- docs/app.md: the API and the dashboard.
