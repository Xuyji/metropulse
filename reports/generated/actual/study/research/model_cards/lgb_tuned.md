# Model card: LightGBM, tuned

**Provenance: actual results.** Research model for historical replay of public data. Not deployed, not validated for operational use.

## What it is
Global gradient-boosted trees; configuration chosen by random search on the tuning folds only.

## Training
Fit on 350 days of targets; early stopping on the last 14 days before the fold origin. Direct multi-horizon (1 h, 6 h, 24 h); no recursion.
Hyperparameters: `{"objective": "tweedie", "learning_rate": 0.1, "num_leaves": 255, "min_data_in_leaf": 1000, "feature_fraction": 0.9, "lambda_l2": 1.0, "tweedie_variance_power": 1.5}`

## Intended use
Benchmarking hourly completed-trip forecasts per NYC taxi zone.

## Evaluation
Rolling-origin CV (3 selection folds of 28 days, origins 2024-08-01..2024-12-01):
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 10.561 | 20.205 | 0.103 | -0.315 | 2.206 | 0.000 |
| 6 | 12.467 | 25.071 | 0.121 | -0.400 | 3.192 | 0.000 |
| 24 | 12.428 | 25.196 | 0.121 | -0.373 | 3.219 | 0.000 |

Final test 2025-01-01..2025-12-31, model frozen at the end of development:
| horizon | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|
| 1 | 10.863 | 20.941 | 0.103 | 0.264 | 2.323 | 0.000 |
| 6 | 12.837 | 25.839 | 0.121 | 0.106 | 3.438 | 0.000 |
| 24 | 12.830 | 26.167 | 0.121 | 0.142 | 3.475 | 0.000 |

By zone volume segment (segments from the training window):
| segment | n | mae | wape |
|---|---|---|---|
| 10_50_per_h | 1418796.000 | 5.375 | 0.175 |
| 1_10_per_h | 525480.000 | 1.839 | 0.380 |
| over_50_per_h | 4755594.000 | 15.882 | 0.110 |
| under_1_per_h | 210192.000 | 0.116 | 1.091 |

Quarterly refit vs frozen (ratio of summed absolute errors, 95% block-bootstrap CI):
| horizon | ratio | ci_low | ci_high |
|---|---|---|---|
| all | 0.991 | 0.983 | 0.998 |
| 1 | 0.991 | 0.984 | 0.997 |
| 6 | 0.991 | 0.981 | 0.998 |
| 24 | 0.992 | 0.983 | 0.999 |

## Limitations
- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.
- No weather or event inputs; holidays are federal only.
- One final test period: a single realization, not a distribution of outcomes.

## Data and privacy
Aggregated zone-hour counts from public TLC records; no personal data.
