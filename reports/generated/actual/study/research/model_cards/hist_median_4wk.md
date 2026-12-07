# Model card: Four-week historical median

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Median of the same hour in each of the previous 4 weeks.

## Training
No parameters; nothing is fitted. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |
| 6 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |
| 24 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| 6 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| 24 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 6.280 | 0.204 |
| 1_10_per_h | 525480.000 | 2.035 | 0.420 |
| over_50_per_h | 4755594.000 | 20.136 | 0.140 |
| under_1_per_h | 210192.000 | 0.106 | 0.994 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
