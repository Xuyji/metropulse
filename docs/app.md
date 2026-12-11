# MetroPulse app and API

A Streamlit decision-intelligence app over a typed FastAPI service. Every number on screen is
read through the API from an artifact the pipeline computed. Nothing is generated to fill space.
Historical replay of public TLC data: not a live feed, not production (ADR-0010).

## Provenance, shown on every panel

| Badge | Meaning |
|---|---|
| Historical observation | Completed trips from public TLC records |
| Forecast (past period, vs actual) | Model predictions for 2025, next to what happened |
| Evaluation metric | Errors and calibration computed on held-out data |
| SIMULATED scenario | Hypothetical fleet outcomes under stated assumptions |
| Reference data | Taxi-zone geometry and names |

Each API response carries `provenance` and the `sources` it read. `GET /provenance` returns the
serving manifest with the SHA-256 of every input file.

## Pages

| Page | What it shows | Source |
|---|---|---|
| Executive Overview | monthly volume by borough, zone map, 2025 accuracy by model and horizon, stress-period error, monitoring alerts | serving, research, reliability |
| Geospatial Intelligence | zone choropleths (mean trips, median wait by year and hour), predicted vs actual maps on one colour scale, wait-time histograms, OD flow arcs | serving, gold OD |
| Forecasting Lab | model comparison with block-bootstrap intervals (CV or final), forecast vs actual with the 80% band, zone error map | research, serving |
| Decision Optimizer | runs the simulator for a chosen day, fleet, shock, cost and minimum service; policy table, tradeoff, allocation maps; precomputed sensitivity | `POST /optimization/scenarios`, fleet |
| ML Observability | Phase 6 replay: alerts by family and week, CUSUM, calibrated coverage band, drift-method comparison, slice flags, anomalies, schema, skew, gates, retraining backtest, champion-challenger and registry events; then the pilot monitor (model versions, weekly coverage, PSI heatmap, alerts), data-quality counts, MLflow runs | phase6 (`GET /monitoring`), reliability, warehouse runs, MLflow |
| Research & Methodology | the project's own docs rendered in place, reproduction commands, provenance manifest | docs/ |

The 80% band on forecasts comes from residual quantiles of the tuned model on the 2024 selection
folds (per horizon and volume segment), applied to 2025. Observed 2025 coverage: 79.3%.

## API

Interactive docs at `http://localhost:8000/docs`; the spec is committed as `docs/openapi.json`
(a test fails if it drifts from the code). Main routes:

| Route | Provenance |
|---|---|
| `GET /health`, `GET /provenance` | meta |
| `GET /zones`, `GET /zones/geojson` | reference |
| `GET /zones/stats?year=&hour_of_day=`, `GET /zones/{id}/history?start=&end=` (<= 31 days) | historical |
| `GET /volume/monthly`, `GET /waits/{id}`, `GET /od/flows?origin=&top=` | historical |
| `GET /forecasts?zone_id=&horizon=&start=&end=`, `GET /forecasts/snapshot`, `GET /forecasts/range` | forecast |
| `GET /metrics/tables`, `GET /metrics/tables/{name}` (whitelisted), `GET /metrics/intervals`, `GET /model-health` | evaluation |
| `GET /monitoring` (Phase 6 replay; profile from `METROPULSE_MONITORING_PROFILE`, default `extended`) | evaluation |
| `GET /optimization/bounds`, `POST /optimization/scenarios` | simulated |

Errors: 422 for invalid input (with the reason), 404 for unknown tables or empty ranges, 503 when an
artifact is missing (the message names the command that builds it).

## Prepare data (once)

```bash
uv sync --extra ml --extra tracking --extra opt --extra api --extra app --extra geo
uv run metropulse --profile study ingest && uv run metropulse --profile study warehouse
uv run metropulse --profile study research && uv run metropulse --profile study fleet
uv run metropulse --profile pilot ingest && uv run metropulse --profile pilot warehouse
uv run metropulse --profile pilot reliability
uv run metropulse --profile study serving     # app artifacts, ~80 s
```

## Run locally

```bash
uv run uvicorn metropulse.api.main:app --port 8000          # API
METROPULSE_API_URL=http://127.0.0.1:8000 uv run streamlit run app/main.py   # app via HTTP
uv run streamlit run app/main.py                              # or: app with the API in-process
```

## Run in containers

```bash
docker compose up --build     # API :8000, app :8501, both bound to 127.0.0.1
```
The image holds code only; `./data` and `./reports` are mounted read-only. **Not verified:** the
image has not been built on the development machine (Docker was not installed there); the API and
app were verified by running them directly and through the integration tests.

## Tests

`tests/test_api.py` (every route's provenance, errors, reprojection, simulation conservation,
OpenAPI drift) and `tests/test_app.py` (every page renders headless via Streamlit AppTest, a
scenario runs end to end, missing artifacts show a warning) run on a complete synthetic artifact
set built by `tests/app_fixtures.py`.
