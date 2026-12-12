# Phase 4: probabilistic forecasting and uncertainty (2025, out of sample)

Protocol: docs/adr/0016-phase4-probabilistic-forecasting-protocol.md. Months:
2025-01-01 to 2025-12-01. Decision rule: ADR-0016: simultaneous interval for the mean-WIS ratio vs static entirely below 1; 80% coverage within 2 points of nominal overall and near holidays; no regime slice more than 5 points worse than static

**Adopted interval method: regime.**

## All methods (2025)
| method | cov_50 | cov_80 | cov_95 | width_80 | wis | pinball | calibration_error | abs_err_median | zones_outside_75_85 | fw_ci_low | fw_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aci | 0.4968 | 0.7994 | 0.95 | 54.28 | 9.838 | 4.919 | 0.00128 | 12.08 | 0.01141 | 1.133 | 1.503 |
| aci_g0.001 | 0.4962 | 0.7988 | 0.9502 | 38.16 | 7.055 | 3.527 | 0.001731 | 12.08 | 0.02662 | 0.9154 | 0.939 |
| aci_g0.02 | 0.4971 | 0.8006 | 0.9506 | 256.2 | 23.87 | 11.93 | 0.001353 | 12.08 | 0.01901 | 2.507 | 3.89 |
| cqr | 0.4977 | 0.8 | 0.95 | 37.02 | 6.797 | 3.399 | 0.0007902 | 12.01 | 0.07605 | 0.8853 | 0.8984 |
| geo | 0.5116 | 0.8062 | 0.9523 | 38.77 | 6.922 | 3.461 | 0.006684 | 12.08 | 0.03042 | 0.9029 | 0.915 |
| nb | 0.6573 | 0.891 | 0.9683 | 46.53 | 7.091 | 3.545 | 0.08888 | 12.05 | 0.8479 | 0.9235 | 0.9369 |
| nb_conformal | 0.5038 | 0.8028 | 0.9512 | 37.54 | 6.976 | 3.488 | 0.002588 | 12.08 | 0.3232 | 0.9105 | 0.922 |
| qr | 0.4614 | 0.7505 | 0.9365 | 36.16 | 6.8 | 3.4 | 0.03388 | 12.01 | 0.05323 | 0.8854 | 0.8992 |
| regime | 0.5041 | 0.8035 | 0.952 | 37.72 | 6.924 | 3.462 | 0.003186 | 12.08 | 0.3308 | 0.9046 | 0.9118 |
| static | 0.5055 | 0.8021 | 0.9514 | 34.16 | 7.623 | 3.812 | 0.003029 | 12.06 | 0.7871 | nan | nan |
| weighted | 0.5002 | 0.7996 | 0.9494 | 37.28 | 6.976 | 3.488 | 0.0004097 | 12.08 | 0.3346 | 0.9108 | 0.9209 |

## Decision per method
| method | passes | wis | wis_better | calibrated | regimes_no_worse |
|---|---|---|---|---|---|
| qr | False | 6.8 | True | False | False |
| cqr | False | 6.797 | True | False | True |
| nb | False | 7.091 | True | False | True |
| nb_conformal | False | 6.976 | True | False | True |
| regime | True | 6.924 | True | True | True |
| geo | False | 6.922 | True | False | True |
| aci | False | 9.838 | False | False | True |
| weighted | False | 6.976 | True | False | True |

## Regimes and stress (static vs the adopted method)
| method | slice | value | n | cov_80 | width_80 | wis | calibration_error |
|---|---|---|---|---|---|---|---|
| regime | near_holiday | no | 6304110 | 0.8046 | 37.01 | 6.642 | 0.00405 |
| regime | near_holiday | yes | 605952 | 0.7916 | 45.19 | 9.858 | 0.005803 |
| regime | observed_severe_weather | no | 6798024 | 0.8058 | 37.66 | 6.822 | 0.005106 |
| regime | observed_severe_weather | yes | 112038 | 0.6609 | 41.58 | 13.1 | 0.1133 |
| regime | regime | holiday | 718779 | 0.7956 | 45.68 | 9.973 | 0.002872 |
| regime | regime | normal | 6075300 | 0.8045 | 36.62 | 6.526 | 0.003931 |
| regime | regime | severe_forecast | 115983 | 0.8008 | 46.37 | 8.9 | 0.001668 |
| regime | stress_period | congestion_pricing_launch | 265104 | 0.7912 | 36.49 | 6.559 | 0.006691 |
| regime | stress_period | none | 6323046 | 0.8083 | 37.66 | 6.779 | 0.006926 |
| regime | stress_period | thanksgiving_2025 | 94680 | 0.7275 | 42.2 | 10.18 | 0.05617 |
| regime | stress_period | year_end_holidays_2025 | 227232 | 0.7159 | 39.11 | 10.04 | 0.06507 |
| regime | unusual_demand_day | no | 6607086 | 0.8066 | 37.65 | 6.817 | 0.005651 |
| regime | unusual_demand_day | yes | 302976 | 0.735 | 39.25 | 9.254 | 0.05059 |
| static | near_holiday | no | 6304110 | 0.8095 | 34.16 | 7.305 | 0.009019 |
| static | near_holiday | yes | 605952 | 0.7258 | 34.15 | 10.93 | 0.05929 |
| static | observed_severe_weather | no | 6798024 | 0.8046 | 34.16 | 7.505 | 0.004951 |
| static | observed_severe_weather | yes | 112038 | 0.6519 | 34.25 | 14.79 | 0.1136 |
| static | regime | holiday | 718779 | 0.727 | 34.16 | 11.06 | 0.05855 |
| static | regime | normal | 6075300 | 0.8122 | 34.16 | 7.169 | 0.0112 |
| static | regime | severe_forecast | 115983 | 0.7414 | 34.3 | 10.11 | 0.04345 |
| static | stress_period | congestion_pricing_launch | 265104 | 0.8113 | 34.38 | 7.22 | 0.01014 |
| static | stress_period | none | 6323046 | 0.8066 | 34.16 | 7.454 | 0.006734 |
| static | stress_period | thanksgiving_2025 | 94680 | 0.6909 | 33.93 | 11.49 | 0.08713 |
| static | stress_period | year_end_holidays_2025 | 227232 | 0.713 | 34.01 | 11.2 | 0.07081 |
| static | unusual_demand_day | no | 6607086 | 0.8056 | 34.16 | 7.506 | 0.005885 |
| static | unusual_demand_day | yes | 302976 | 0.726 | 34.18 | 10.17 | 0.05926 |

## Negative binomial randomised PIT (uniform if well specified)
| Unnamed: 0 | share |
|---|---|
| 0 | 0.06442 |
| 1 | 0.08261 |
| 2 | 0.1034 |
| 3 | 0.1189 |
| 4 | 0.1278 |
| 5 | 0.1282 |
| 6 | 0.1204 |
| 7 | 0.1046 |
| 8 | 0.0829 |
| 9 | 0.06684 |

## Uncertainty-aware anomaly detection (regime)
Flag: two-sided tail p-value < 0.01. Ordinary hours flagged: 0.65%
(nominal 1%); the MAD baseline flags 9.05% of them.

| kind | rows | flag_rate | mad_flag_rate |
|---|---|---|---|
| near_holiday | 422904 | 0.02513 | 0.1461 |
| observed_severe_weather | 94680 | 0.04253 | 0.2679 |
| ordinary | 5638983 | 0.006528 | 0.09048 |
| stress_period | 587016 | 0.01896 | 0.1455 |
| unusual_demand_day | 166479 | 0.02375 | 0.1564 |

Zone-days (Bonferroni over hours, Benjamini-Hochberg at 5% across zones per day):

| kind | zone_days | zone_day_flag_rate |
|---|---|---|
| near_holiday | 6049 | 0.03406 |
| ordinary | 79426 | 6.295e-05 |
| stress_period | 8153 | 0 |
| unusual_demand_day | 2367 | 0.0004225 |

**SIMULATED** injected anomalies (1% of zone-hours):

| factor | injected | recall | mad_recall |
|---|---|---|---|
| 0.5 | 69096 | 0.3128 | 0.7107 |
| 1.5 | 69096 | 0.336 | 0.6672 |
| 2 | 69096 | 0.765 | 0.8316 |

By volume segment:

| factor | segment | injected | recall | mad_recall |
|---|---|---|---|---|
| 0.5 | 10_50_per_h | 14175 | 0.003245 | 0.6399 |
| 0.5 | 1_10_per_h | 5245 | 0.001335 | 0.1956 |
| 0.5 | over_50_per_h | 47499 | 0.4539 | 0.8209 |
| 0.5 | under_1_per_h | 2177 | 0 | 0.005972 |
| 1.5 | 10_50_per_h | 14175 | 0.1261 | 0.5584 |
| 1.5 | 1_10_per_h | 5245 | 0.06311 | 0.2869 |
| 1.5 | over_50_per_h | 47499 | 0.4439 | 0.7696 |
| 1.5 | under_1_per_h | 2177 | 0.005512 | 0.05696 |
| 2 | 10_50_per_h | 14175 | 0.5661 | 0.7869 |
| 2 | 1_10_per_h | 5245 | 0.1935 | 0.4561 |
| 2 | over_50_per_h | 47499 | 0.9217 | 0.9219 |
| 2 | under_1_per_h | 2177 | 0.01654 | 0.05834 |

## Accuracy versus calibration
Interval methods (same point model):

| method | abs_err_median | calibration_error | wis | cov_80 | width_80 |
|---|---|---|---|---|---|
| aci | 12.08 | 0.00128 | 9.838 | 0.7994 | 54.28 |
| aci_g0.001 | 12.08 | 0.001731 | 7.055 | 0.7988 | 38.16 |
| aci_g0.02 | 12.08 | 0.001353 | 23.87 | 0.8006 | 256.2 |
| cqr | 12.01 | 0.0007902 | 6.797 | 0.8 | 37.02 |
| geo | 12.08 | 0.006684 | 6.922 | 0.8062 | 38.77 |
| nb | 12.05 | 0.08888 | 7.091 | 0.891 | 46.53 |
| nb_conformal | 12.08 | 0.002588 | 6.976 | 0.8028 | 37.54 |
| qr | 12.01 | 0.03388 | 6.8 | 0.7505 | 36.16 |
| regime | 12.08 | 0.003186 | 6.924 | 0.8035 | 37.72 |
| static | 12.06 | 0.003029 | 7.623 | 0.8021 | 34.16 |
| weighted | 12.08 | 0.0004097 | 6.976 | 0.7996 | 37.28 |

Phase 1 point models, each with nb_conformal intervals (nb_conformal within each Phase 1 selection fold: days 1-14 calibrate, days 15+ score.). Spearman correlation
between MAE and calibration error across 12 models:
0.61.

| candidate | mae | wis | calibration_error | cov_80 | width_80 |
|---|---|---|---|---|---|
| lgb_flow | 11.82 | 6.735 | 0.008234 | 0.7916 | 36.25 |
| lgb_knn | 11.88 | 6.771 | 0.008143 | 0.7909 | 36.28 |
| xgb_optuna | 11.92 | 6.803 | 0.006663 | 0.7928 | 36.66 |
| ens_stack | 11.93 | 6.803 | 0.008441 | 0.7903 | 36.44 |
| lgb_incumbent | 11.95 | 6.81 | 0.008579 | 0.7908 | 36.48 |
| hurdle | 11.95 | 6.811 | 0.008632 | 0.7908 | 36.5 |
| zip_glm | 11.96 | 6.819 | 0.008451 | 0.7907 | 36.57 |
| ens_mean | 11.99 | 6.836 | 0.00829 | 0.7905 | 36.7 |
| lgb_optuna | 12.02 | 6.851 | 0.009647 | 0.7893 | 36.5 |
| mint_zone | 12.1 | 7 | 0.008005 | 0.7907 | 40.76 |
| lgb_selected | 12.42 | 7.171 | 0.01383 | 0.784 | 36.66 |
| cat_optuna | 12.73 | 7.255 | 0.009856 | 0.7878 | 39.01 |

![tradeoff](tradeoff_point_models.png)

## Which guarantees hold here
| Method | Guarantee in theory | Assumption that fails here |
|---|---|---|
| split conformal / CQR | marginal coverage >= 1 - alpha in finite samples | exchangeability (hourly demand is autocorrelated and drifts) |
| Mondrian (`regime`, `geo`) | coverage within each group | exchangeability within the group; regimes are rare, groups small |
| weighted conformal | gap bounded by the weighted total-variation distance | the bound is not computable; the weights are a modelling choice |
| ACI | long-run average coverage -> 1 - alpha for any sequence | nothing conditional: any hour, zone or holiday can be badly covered |
| quantile regression | none in finite samples | consistency only |
| negative binomial | exact if the model is right | correct mean and dispersion |

The coverage numbers above are empirical: they are what these methods achieved on 2025, not
what theory guarantees.
