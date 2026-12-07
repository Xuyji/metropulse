# Model card: Seasonal naive

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Trips in the same wall-clock hour one week before the target.

## Training
No parameters; nothing is fitted. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |
| 6 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |
| 24 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 18.173 | 38.359 | 0.172 | -0.081 | 7.688 | 0.009 |
| 6 | 18.173 | 38.358 | 0.172 | -0.080 | 7.688 | 0.009 |
| 24 | 18.173 | 38.357 | 0.172 | -0.080 | 7.688 | 0.009 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 7.547 | 0.246 |
| 1_10_per_h | 525480.000 | 2.461 | 0.508 |
| over_50_per_h | 4755594.000 | 23.876 | 0.166 |
| under_1_per_h | 210192.000 | 0.132 | 1.244 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
