# MetroPulse: forecasting NYC ride-hail demand, with honest statistics

[![ci](https://github.com/Xuyji/metropulse/actions/workflows/ci.yml/badge.svg)](https://github.com/Xuyji/metropulse/actions/workflows/ci.yml)

**How many Uber and Lyft pickups will each of New York City's 263 taxi zones see in the next 1–24
hours, how sure can we be, and does a better forecast change where idle vehicles should wait?**

- **Data:** 715.5 million trips (715,550,152 NYC TLC public records, 2023–2025, 17.6 GB;
  715,519,433 accepted, 30,719 rejected), aggregated by DuckDB to a 263-zone × 26,304-hour panel.
- **Method:** time-ordered folds, a test year scored once, block-bootstrap intervals with
  multiple-comparison corrections, adoption rules written before results, and a 2026 test period
  scored once behind a hash-checked freeze.
- **Verified result:** a tuned LightGBM has 10.3% error at 1 hour (WAPE), **0.67× the error of a
  seasonal-naive baseline** (95% interval 0.63-0.71) on the 2025 test year. Re-run from a clean
  commit, every compared result table matched exactly.
- **Relevance:** forecasts with 80% intervals, calibrated citywide but not at the airports, for staffing and vehicle positioning; a
  simulated fleet model shows when forecasts help positioning (5 of 7 periods) and when they don't
  (the year-end holidays).

> A historical replay of public data, not a deployed system. Allocation results are
> **SIMULATED** under assumed supply and costs. No business impact is claimed.

**[Live dashboard](https://xuyji.github.io/metropulse/site/index.html)** ·
**[79-second recording](https://xuyji.github.io/metropulse/docs/media/walkthrough.webm)** ·
**[Walkthrough](docs/walkthrough.md)** ·
**[Executive report](docs/executive_report.md)** ·
**[Technical report](docs/research_report.md)** ·
**[Policy study](docs/policy_report.md)**

![Executive overview](docs/images/overview.png)

## Results

| Question | Answer | Evidence |
|---|---|---|
| Is hourly zone demand forecastable? | WAPE 10.3% at 1 h, 12.1% at 6 and 24 h; 0.67× seasonal naive, 0.80× a 4-week median | Verified: 2025 test, scored once |
| Does more modelling pay? | Little: 2 of 11 alternatives beat the incumbent, both graph features (flow-weighted upstream demand, adopted, 0.8% lower error). XGBoost, CatBoost, ensembles, MinT reconciliation did not | Development, Bonferroni over 33 comparisons |
| Does external data help? | None of 8 sources (weather, transit, sports, flights, events, tolls) improved accuracy | Development |
| Are the intervals calibrated? | 80% intervals covered 80.3% in 2025, and 79.2% near holidays (previous method 72.6%). Not in every zone: 33% of zones fall outside 75–85%, and the airports are far below: 52.9% at LaGuardia, 59.5% at JFK | Development |
| Did the 2025 congestion charge cut ride-hail pickups? | −14.3% relative to outer boroughs, but parallel trends fail, the decline predates the charge and it continued at a similar pace in 2026: an association, not an effect | Observational, pre-registered rule |
| Do forecasts improve positioning? | A forecast-driven LP left 1.2–1.7 points less demand unmet than static allocation in 5 of 7 periods, and lost over the year-end holidays | SIMULATED |
| Does it hold on new data? | Yes, relative to the baseline: on Jan–Oct 2026 the frozen model kept its skill (0.993× the 2025 error ratio, 0.919–1.071) and 80% intervals covered 79.4%. Raw WAPE rose from 11.1% to 11.8%, mostly in January and February. Monthly retraining did not help | Verified: 2026 test, scored once |

**Honest negatives:** on 2026 the adopted monthly-refit model was no better than the plain LightGBM
it replaced (1.000, 0.994–1.006); count GLMs were not significantly better than a 4-week median; nothing
reduced error in low-volume zones (mostly Poisson noise); even the observed weather at the target
hour made the model worse; the congestion-pricing estimate fails three of five causal checks.

## How it works

```mermaid
flowchart LR
  A[(TLC Parquet<br/>715.5 M trips)] --> B[DuckDB warehouse<br/>zone x hour panel]
  B --> C[Forecasts<br/>LightGBM]
  C --> D[Conformal intervals<br/>anomaly flags]
  B --> E[Policy study<br/>DiD, synthetic control]
  D --> F[Fleet LPs<br/>SIMULATED]
  C & D & E & F --> G[Results + provenance]
  G --> H[FastAPI] --> I[Streamlit app]
  G --> J[Static site]
```

Python 3.12 · DuckDB · LightGBM · statsmodels · SciPy/HiGHS · OR-Tools · FastAPI · Streamlit ·
uv · GitHub Actions · Docker. Details: [architecture](docs/architecture.md).

## Quick start (no data download)

```bash
git clone https://github.com/Xuyji/metropulse && cd metropulse
uv sync --extra ml --extra tracking --extra opt --extra boost --extra api --extra app --extra geo
uv run pytest -m "not network"          # offline suite on synthetic data
python -m http.server -d site 8000      # the static dashboard at http://127.0.0.1:8000
```

The full pipeline needs the TLC files (about 18 GB) and 32 GB of RAM; every command is in
[docs/app.md](docs/app.md) and [docs/walkthrough.md](docs/walkthrough.md).

## Documentation

| For | Read |
|---|---|
| Decisions and their evidence | [executive_report.md](docs/executive_report.md), [decision_memo.md](docs/decision_memo.md) (SIMULATED) |
| Methods and every result | [research_report.md](docs/research_report.md), [math.md](docs/math.md), [assumptions.md](docs/assumptions.md) |
| Congestion pricing | [policy_report.md](docs/policy_report.md) |
| Models | [demand forecaster](docs/model_cards/demand_forecaster.md), [intervals and anomalies](docs/model_cards/prediction_intervals.md) |
| Data | [dataset.md](docs/dataset.md), [data_limitations.md](docs/data_limitations.md), [data_quality.md](docs/data_quality.md) |
| Engineering | [architecture.md](docs/architecture.md), [benchmarks.md](docs/benchmarks.md), [lineage.md](docs/lineage.md), [app.md](docs/app.md) |
| Releases | [CHANGELOG.md](CHANGELOG.md) |
| Trust | [provenance.md](docs/provenance.md) (generated), [audit_phase10.md](docs/audit_phase10.md), [verification_report.md](docs/verification_report.md), [ADRs](docs/adr/) |

## Reproducibility

Every result records its commit, whether the code had uncommitted changes, the config and lock
file hashes, the seed and the hash of the data manifest ([provenance.md](docs/provenance.md)).
`metropulse --profile study reproduce` re-ran tuning, cross-validation and the final test at
commit `b79a298`: tuned parameters identical and 33 of 33 tables identical. Tests check that the
numbers in this README match their result files.
