# Model card: Negative binomial (NB2) GLM

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Same design as the Poisson GLM; dispersion alpha estimated by the Cameron-Trivedi auxiliary regression on the Poisson fit, then fixed.

## Training
Fit on the 364 days of targets before the fold origin. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 13.710 | 26.163 | 0.133 | 0.850 | 3.633 | 0.000 |
| 6 | 15.188 | 31.133 | 0.148 | 1.090 | 4.791 | 0.000 |
| 24 | 14.671 | 29.943 | 0.143 | 0.991 | 4.482 | 0.000 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 14.043 | 26.951 | 0.133 | 0.734 | 3.815 | 0.000 |
| 6 | 15.339 | 31.403 | 0.145 | 0.918 | 4.941 | 0.000 |
| 24 | 14.995 | 30.604 | 0.142 | 0.866 | 4.701 | 0.000 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 6.052 | 0.197 |
| 1_10_per_h | 525480.000 | 2.094 | 0.432 |
| over_50_per_h | 4755594.000 | 19.418 | 0.135 |
| under_1_per_h | 210192.000 | 0.872 | 8.190 |

Quarterly refit vs frozen (ratio of summed absolute errors, 95% block-bootstrap CI):
| horizon | ratio | ci_low | ci_high |
|---|---|---|---|
| all | 1.000 | 0.998 | 1.002 |
| 1 | 1.000 | 0.997 | 1.002 |
| 6 | 1.000 | 0.998 | 1.002 |
| 24 | 1.000 | 0.998 | 1.002 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
