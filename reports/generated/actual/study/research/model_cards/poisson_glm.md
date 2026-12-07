# Model card: Poisson GLM

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Log-link Poisson regression, one fit per horizon, on log1p lags (origin hour, same hour last week, 4-week mean, 24 h and 7 d means, citywide volume), a holiday flag and Fourier harmonics of hour-of-week (statsmodels IRLS).

## Training
Fit on the 364 days of targets before the fold origin. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 13.645 | 25.595 | 0.133 | 0.190 | 3.595 | 0.000 |
| 6 | 15.017 | 30.526 | 0.146 | 0.315 | 4.698 | 0.000 |
| 24 | 14.566 | 29.624 | 0.142 | 0.346 | 4.432 | 0.000 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 13.975 | 26.364 | 0.132 | 0.093 | 3.767 | 0.000 |
| 6 | 15.216 | 30.972 | 0.144 | 0.063 | 4.899 | 0.000 |
| 24 | 14.861 | 30.326 | 0.141 | 0.071 | 4.675 | 0.000 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 6.064 | 0.197 |
| 1_10_per_h | 525480.000 | 2.143 | 0.442 |
| over_50_per_h | 4755594.000 | 19.249 | 0.134 |
| under_1_per_h | 210192.000 | 0.932 | 8.749 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
