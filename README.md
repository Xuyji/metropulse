# MetroPulse: forecasting NYC ride-hail demand, and a simulated look at where vehicles should wait

**Can you predict how many Uber and Lyft trips each of New York City's 263 taxi zones will see in
the next 1-24 hours, and would better forecasts change where vehicles should wait?**

- **Data:** 715.5 million accepted trips (715,550,152 NYC TLC public records 2023-2025, 17.6 GB; 30,719
  rejected for an unknown pickup zone or time), aggregated to
  an hourly panel of 263 zones × 26,304 hours.
- **Method:** a leakage-safe study. Tuning and model selection ran on separate 2024 folds, and the
  2025 test year was scored once. Block-bootstrap intervals over days are corrected for multiple
  comparisons, and every follow-up model change was tested on 2024 data only.
- **Result:** a tuned LightGBM has 10.3% error at 1 hour (WAPE), **0.67× the error of a
  seasonal-naive baseline** (95% interval 0.63-0.71). Its 80% interval band covered 79.3% of 2025
  outcomes. Re-run from a clean commit, every compared result table matched exactly.
- **Honest negatives:** count GLMs were not significantly better than a 4-week median. No attempt
  to cut low-volume-zone error passed its pre-registered test (most of that error is consistent
  with Poisson noise). Modeling forecast uncertainty in the fleet optimizer did not reduce
  simulated unmet demand overall.

> **Read this as:** a historical replay of public data published after the fact. Fleet results
> are **simulated** under assumed supply and costs. Nothing is deployed in production, there is
> no operator partner, and no business impact is claimed.

**Interactive dashboard:** [`site/index.html`](site/index.html), a single 0.6 MB page with no
data download, published at <https://xuyji.github.io/metropulse/site/index.html>.
**Two-minute walkthrough:** [docs/walkthrough.md](docs/walkthrough.md).
**Full research report:** [docs/research_report.md](docs/research_report.md).

![Dashboard](docs/images/dashboard.png)

## Results at a glance

| Question | Answer (source) |
|---|---|
| Forecast error, 2025 test year | WAPE 10.3% (1 h), 12.1% (6 h, 24 h); seasonal naive 17.2% (`final_horizon.csv`) |
| Better than baselines? | 0.670× seasonal naive (0.630-0.709), 0.796× 4-week median (0.753-0.838); both hold under a Bonferroni correction (`final_comparisons.csv`) |
| Where it fails | Zones under 10 trips/h (38-109% WAPE; under a Poisson approximation most of that error is chance); Thanksgiving 17.5% and year-end 18.7% vs 11.2% on normal days |
| Uncertainty | 80% band covered 79.3% in 2025; holiday coverage in the 2024 calibration experiments 75.8% |
| Reproducible? | Re-run from commit `b79a298`: tuned parameters and all 33 tables identical (`reports/generated/reproduction/`) |
| Fleet allocation (SIMULATED) | The forecast-driven LP served more demand than a static allocation in 5 of 7 seasonal windows (1.2-1.7 points less unmet), but not over the holidays |

## Quick start (no data download)

```bash
git clone https://github.com/Xuyji/metropulse && cd metropulse
uv sync --extra ml --extra tracking --extra opt --extra api --extra app --extra geo
uv run pytest -m "not network"          # the offline test suite, on synthetic data, ~4 min
python -m http.server -d site 8000      # then open http://127.0.0.1:8000
```

Every number in this README is in a committed file under `reports/generated/`. Re-running the
pipeline itself needs the TLC data; see [Reproduction](#reproduction).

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
  A --> UI[Streamlit: 8 pages]
  G -->|2024 only| X[experiments: low-volume variants,<br/>interval calibration]
  R --> P[reproduce: re-run from a commit,<br/>cell-by-cell comparison]
  R --> W[site/index.html: static dashboard,<br/>GitHub Pages]
  X --> W
  F --> W
```

- **Storage.** Parquet and DuckDB files; no database server. Every artifact is written through
  `metropulse.ops`: under a temporary name, moved into place only on success, and stamped with
  the git commit and a config hash.
- **Code.** `src/metropulse/`: `warehouse.py`, `features.py`, `research.py`, `evaluation.py`,
  `intervals.py`, `fleet.py`, `decision.py`, `contracts.py`, `experiments.py`, `reproduce.py`,
  `site.py`, `api/`, `ui/`.
- **Design records.** docs/architecture.md and 12 ADRs in docs/adr/.

## Dataset provenance

| | |
|---|---|
| Source | NYC TLC [trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), HVFHV monthly Parquet, plus the taxi-zone lookup and shapefile |
| Period | 2023-01 to 2025-12 (36 files, 17.56 GB) |
| Rows | 715,550,152 trip records: Uber (HV0003) 522,242,674, Lyft (HV0005) 193,307,478; 715,519,433 accepted |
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
  - **Final test: calendar 2025, scored once** after every choice was frozen. It is now a
    historical benchmark: later questions were answered on 2024 data (ADR-0012). MLflow holds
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

## Follow-up experiments on 2024 data only (ADR-0012)

After the original study, 2025 became a **historical benchmark**: it is not used to choose
anything. Follow-up questions were tested on the development period:
- `metropulse experiments` cuts the panel at 2024-12-31 before building features.
- The adoption rules were written in code before the runs.
- Failures are reported alongside successes.

**Can error in low-volume zones (under 10 trips/h) be reduced?** No variant passed the rule.
Model-selection folds 2024-08/10/12, 169,344 low-volume zone-hours; MAE ratio vs tuned LightGBM
with Bonferroni-corrected simultaneous intervals over 12 comparisons
(`reports/generated/actual/study/experiments/`):

| Variant | Low-volume MAE ratio | Simultaneous interval | All-zone MAE ratio |
|---|---|---|---|
| Spatial pooling (mean of the 6 nearest zones' recent volume) | 0.9995 | 0.997-1.002 | **0.994** (0.988-0.998) |
| Poisson loss instead of Tweedie | 1.014 | 1.009-1.019 | 1.003 |
| Separate model for low-volume zones | 1.005 | 1.001-1.010 | 1.000 |
| Hierarchical middle-out (borough forecast × 28-day zone share) | 1.286 | 1.230-1.334 | 1.003 |
| Half middle-out, half LightGBM | 1.082 | 1.056-1.104 | 1.001 |
| Negative binomial GLM | 1.308 | 1.286-1.331 | 1.229 |

- **Little room to improve:** low-volume MAE is 1.28 trips against an approximate Poisson noise
  floor of 1.12. If the model's forecast were the true mean and counts were Poisson, about 87% of
  that error would be pure chance.
- **Spatial pooling:** a small but significant gain over all zones (0.6%), not in the targeted
  segment. It is a candidate for a future pre-registered test, not adopted after the fact.

**Do holiday-aware or regime-aware intervals calibrate better?** Not under the rule. Thirteen
monthly folds (Dec 2023 to Dec 2024), each band calibrated only on earlier months; 6.3 million
zone-hours in the 11 evaluated months:

| Method | Coverage, all | Near holidays | Interval score |
|---|---|---|---|
| Static per horizon × segment (current) | 81.7% | 75.8% | 69.66 |
| Holiday-aware widening | 82.3% | 84.3% | 69.68 |
| Most recent month only | 79.9% | 73.9% | 69.57 |
| Poisson-scaled band | 81.6% | 72.8% | **61.75** |

- **Poisson-scaled band:** the best interval score, but holiday coverage got worse. Coverage also
  became uneven by zone size: 99% in near-empty zones, 78% in busy ones.
- **Holiday-aware widening:** over-corrects (84.3%).
- **Decision:** the static band stays, and 2025 was not re-scored.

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

### Across seasons, holidays and demand regimes (SIMULATED)

The same five policies on 91 days in seven windows, fall 2024 to fall 2025: Thanksgiving, the
year-end holidays, the congestion-pricing launch, spring, summer, and two falls
(`reports/generated/synthetic/study/fleet_windows/`). Each window is calibrated on its own
previous 8 weeks and sizes the fleet for its own mean hour, so compare policies within a window.

| Window | Unmet, point-forecast LP | Static minus point LP (points) | Scenario LP minus point LP |
|---|---|---|---|
| Fall 2024 | 27.2% | +1.71 [+1.28, +2.17] | -0.04 [-0.11, +0.03] |
| Thanksgiving 2024 | 24.1% | +0.41 [-0.73, +1.38] | -0.19 [-0.38, -0.00] |
| Year-end holidays 2024 | 20.3% | **-0.52 [-1.01, -0.08]** | -0.23 [-0.43, -0.02] |
| Congestion-pricing launch 2025 | 26.3% | +1.17 [+0.81, +1.53] | **+0.50 [+0.34, +0.64]** |
| Spring 2025 | 24.0% | +1.56 [+1.24, +1.90] | -0.02 [-0.17, +0.13] |
| Summer 2025 | 23.8% | +1.55 [+1.38, +1.76] | +0.01 [-0.15, +0.17] |
| Fall 2025 | 29.2% | +1.53 [+1.21, +1.91] | -0.01 [-0.09, +0.08] |

- **Static allocation:** the forecast-driven LP beats it everywhere except the holidays. There
  the optimizer's 4-week-median forecast is wrong and static allocation does as well or better.
- **Modeling uncertainty:** the scenario LP helps a little over the holidays, hurts during the
  congestion-pricing launch, and is neutral across all 91 days (+0.02 [-0.05, +0.09]).
- **Sensitivity** (year-end and summer windows, 7 days each):
  - The scenario LP helps when repositioning is cheap (summer, cost 0.1: -0.95 points) and hurts
    when it is expensive (cost 2.0: +1.31).
  - A larger fleet (1.25×) cuts unmet demand to 9-11%.
  - The minimum-service rule for low-volume zones raises their service (summer 67% → 76%) with
    no change in total unmet demand.
- **Consistency check:** the fall 2024 window reproduces the original 14-day study exactly.

## Dashboards

- **Public static page:** `site/index.html`. It is built by `metropulse --profile study site` from
  committed result files: inline SVG, no external scripts, 0.6 MB, no data download.
  `.github/workflows/jekyll-gh-pages.yml` publishes the repository with GitHub Pages, so the page
  is at https://xuyji.github.io/metropulse/site/index.html.
- **Full local app:** eight Streamlit pages read everything through the API. Every panel names its source file and
provenance class: historical observation, forecast, evaluation metric, or simulated scenario.

| Executive overview | Forecasting lab |
|---|---|
| ![Executive overview](docs/images/overview.png) | ![Forecasting lab](docs/images/forecasting.png) |
| **Geospatial intelligence** | **Decision optimizer (simulated)** |
| ![Geospatial](docs/images/geospatial.png) | ![Decision optimizer](docs/images/optimizer.png) |
| **ML observability** | |
| ![ML observability](docs/images/observability.png) | |

## Reproducibility

- **Run records.** Every run records the commit and whether the tree had uncommitted changes,
  the config hash and seed, key package versions, the `uv.lock` hash and the hash of the bronze
  manifest (which lists every source file's SHA-256). The study's `run.json` records this per
  stage.
- **Reproduction.** `metropulse --profile study reproduce` re-runs tuning, CV and the final stage
  from a clean commit in a scratch directory, and compares every table cell by cell with the
  stored results. At commit `b79a298` it gave identical tuned hyperparameters and **33 of 33
  tables identical** (maximum relative difference 0; only wall-clock columns excluded),
  `reports/generated/reproduction/b79a298/`. Re-running the final stage with an unchanged recipe
  checks reproducibility; it selects nothing.
- **Determinism.** Seeds come from config, sampling is a deterministic hash, and dependencies are
  pinned in `uv.lock`.
- **CI.** GitHub Actions runs lint, type checks and tests, a dependency audit and a secret scan,
  and builds the Docker image, then checks that the container answers `/health`. All three jobs
  passed on commit `3f82faf` (run 47987651254).

## Measured local performance

From docs/benchmarks.md: one i5-13400F desktop with 32 GB RAM, at commit `6b955ff`. Raw JSON is
in `reports/generated/benchmarks/20261207T041117Z/`.

- **Warehouse build:** 36 months, 715.6 M trip records in 256 s (peak memory 21.3 GB); 7 months in 24 s.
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
uv run pytest -m "not network"                      # offline tests, synthetic data
uv run metropulse --profile small ingest            # smoke run: 1 month, 1% sample
uv run metropulse --profile small warehouse
uv run metropulse --profile small reliability

uv run metropulse --profile study ingest            # 36 files, 17.6 GB
uv run metropulse --profile study warehouse         # ~4.5 min here
uv run metropulse --profile study research          # eda, tune, cv, ablation, final, persistence, report (~1.8 h here)
uv run metropulse --profile study fleet             # SIMULATED policies + sensitivity
uv run metropulse --profile study fleet --windows   # SIMULATED, 7 seasonal windows
uv run metropulse --profile study experiments       # 2024-only follow-up experiments
uv run metropulse --profile study reproduce         # re-run tune, cv, final; compare cell by cell
uv run metropulse --profile study site              # rebuild site/index.html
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
- **Containers.** `docker compose up --build` is defined. CI builds the image and checks that
  it answers `/health`; it has not been built on the development machine (no Docker there).

## Limitations

- **Completed trips only.** True demand, unserved requests and supply are not observed. Wait
  times are conditional on completion.
- **Operator-view features.** The forecasts assume live access to completed-trip counts. The
  public files arrive monthly with a delay.
- **Two companies, uneven geography.** Uber and Lyft only. Manhattan has 38.8% of trips, Staten
  Island 1.5%. Pooled metrics are dominated by busy zones, and relative error in low-volume
  zones is high (38% WAPE at 1-10 trips/h).
- **One test year.** The 2025 test is a single year, scored once; it is now a historical
  benchmark. The follow-up experiments have less test data (three 28-day folds for point
  forecasts, eleven months for intervals) and may miss small effects. The reliability run covers
  three winter months.
- **Hyperparameter search was small.** 8 random trials; some hit the 1,000-round cap.
- **The simulator is a fluid model with assumed fleet size, costs and capacities.** Unmet demand
  is lost, not queued. Its absolute numbers mean nothing outside the model.
- **The optimizer uses a 4-week-median forecast,** not the study's LightGBM, which is why
  holidays defeat it.
- **Engineering scope.**
  - One machine, never deployed as a service; only the static dashboard is published.
  - The original tuning, CV, final-test, reliability and single-window fleet records predate the
    first commit (`commit: null`). The reproduction at `b79a298` re-created the forecasting
    results from a committed tree with identical outputs. The experiments (`bc68cb0`), the fleet
    windows (`5be3ab9`) and the benchmarks (`6b955ff`) were run at clean commits.

## Future research directions

- **A public-data forecaster:** features restricted to data actually published at forecast
  time, to measure what the operator-view assumption is worth.
- **Better forecasts in the optimizer:** feed LightGBM forecasts and its calibrated band into
  the LP instead of the 4-week median. The holiday windows show the forecast is the weak link.
- **Spatial pooling, pre-registered:** it lowered all-zone error 0.6% in the 2024 experiments;
  test it as a primary hypothesis on new data.
- **Conditional calibration:** the Poisson-scaled band had the best interval score but uneven
  coverage by zone size; a band scaled per segment and per holiday regime is the next candidate.
- **Censoring-aware demand estimation:** for example, treat volume in supply-constrained hours
  as a lower bound.
- **Hierarchical reconciliation** (MinT) across zone, borough and city instead of bottom-up sums.
- **Holiday-specific features and external covariates** that are published in advance (event
  calendars, weather forecasts), tested under the same rolling-origin protocol.
- **A longer test horizon:** repeat the final evaluation on 2026 data once published, without
  changing the model.

## Documentation

- docs/walkthrough.md: the project in two minutes.
- docs/research_report.md: the forecasting study, the 2024 follow-up experiments, and the
  reproduction.
- docs/adr/0012-historical-benchmark-and-dev-experiments.md: why 2025 is no longer "untouched".
- docs/decision_memo.md and docs/optimization.md: the fleet simulation.
- docs/reliability.md and docs/monitoring.md: intervals and drift.
- docs/data_limitations.md and docs/data_quality.md: what the data can and cannot measure.
- docs/benchmarks.md: measured performance.
- docs/audit_report.md: an adversarial audit of this project.
- docs/verification_report.md: what was and was not verified.
- docs/app.md: the API and the dashboard.
