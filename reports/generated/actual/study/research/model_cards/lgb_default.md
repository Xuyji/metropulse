# Model card: LightGBM, default configuration

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Global gradient-boosted trees over all zones and horizons with LightGBM's default-style settings (see hyperparameters).

## Training
Fit on 350 days of targets; early stopping on the last 14 days before the fold origin. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.
Hyperparameters: `{"objective": "regression", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 20}`

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 11.312 | 21.053 | 0.110 | -0.157 | 2.670 | 0.002 |
| 6 | 13.257 | 26.079 | 0.129 | -0.077 | 3.662 | 0.001 |
| 24 | 13.116 | 25.987 | 0.127 | -0.049 | 3.642 | 0.001 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 11.616 | 21.548 | 0.110 | 0.426 | 2.772 | 0.002 |
| 6 | 13.550 | 26.614 | 0.128 | 0.516 | 3.856 | 0.001 |
| 24 | 13.530 | 26.988 | 0.128 | 0.501 | 3.960 | 0.001 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 5.845 | 0.190 |
| 1_10_per_h | 525480.000 | 2.056 | 0.425 |
| over_50_per_h | 4755594.000 | 16.747 | 0.116 |
| under_1_per_h | 210192.000 | 0.559 | 5.247 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
