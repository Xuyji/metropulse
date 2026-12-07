# MetroPulse observability report: profile `small`

**Provenance: actual** (public TLC HVFHV records; historical replay, not a live feed).
Coverage numbers below are *observed* on a later test period. No coverage guarantee is
claimed: conformal guarantees assume exchangeability, which hourly demand under drift violates.

## Model version
- model_version `6dba062a8ec6` (hash of model config, feature lists, library versions)
- lightgbm 4.7.0, python 3.12.1, metropulse 0.0.1
- splits by target date: train <= 2023-01-19 < calib <= 2023-01-25 < test
- rows (demand): {'train': 233281, 'calib': 75744, 'test': 75744}; rows (wait trips): {'train': 106888, 'calib': 38369, 'test': 37691}
- run time 11.7 s (demand fit 2.5 s)

## Data quality
- input trips 185216, rejected 9 (unknown pickup zone or hour); warehouse build 15.0 s
- panel zone-hours with missing data: 0; DST-labeled zone-hours excluded from modeling: 0

| month | input_rows | accepted_rows | rej_missing_pickup_time | rej_invalid_pickup_zone | rej_pickup_outside_file_month | dropoff_before_pickup | missing_request_time | pickup_before_request | wait_over_1h | missing_on_scene_time | trip_time_mismatch_5min | invalid_dropoff_zone | nonpositive_miles | miles_over_100 | trip_over_6h | negative_fare |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-01 | 185216 | 185207 | 0 | 9 | 0 | 0 | 0 | 2241 | 5 | 49163 | 2 | 7187 | 35 | 15 | 0 | 123 |

## Demand forecast: calibrated vs uncalibrated (test period)
Raw quantile crossing rate before correction: calib 0.0374, test 0.0354 (fixed by monotone rearrangement).
Point forecast on the same 75744 test rows: model median MAE 0.688 vs seasonal naive (same hour last week) 0.871 (0 rows lacked a seasonal value).

| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | all | 75744 | 0.895 | 0.024 | 0.081 | 2.253 | 2.971 | 0.214 | 0.688 | 0.095 |
| cqr_global | all | 75744 | 0.895 | 0.024 | 0.081 | 2.253 | 2.971 | 0.214 | 0.688 | 0.095 |
| cqr_by_horizon_segment | all | 75744 | 0.895 | 0.024 | 0.081 | 2.253 | 2.971 | 0.214 | 0.688 | 0.095 |

### By horizon
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | 1 | 37872 | 0.897 | 0.023 | 0.079 | 2.253 | 2.945 | 0.212 | 0.682 | 0.097 |
| uncalibrated | 24 | 37872 | 0.893 | 0.025 | 0.082 | 2.252 | 2.996 | 0.215 | 0.693 | 0.093 |
| cqr_by_horizon_segment | 1 | 37872 | 0.897 | 0.023 | 0.079 | 2.253 | 2.945 | 0.212 | 0.682 | 0.097 |
| cqr_by_horizon_segment | 24 | 37872 | 0.893 | 0.025 | 0.082 | 2.252 | 2.996 | 0.215 | 0.693 | 0.093 |

### By volume segment (zone mean trips/hour in training)
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | 1_10_per_h | 27360 | 0.828 | 0.063 | 0.109 | 3.621 | 4.902 | 0.359 | 1.173 | 0.028 |
| uncalibrated | under_1_per_h | 48384 | 0.933 | 0.002 | 0.065 | 1.479 | 1.879 | 0.131 | 0.413 | 0.133 |
| cqr_by_horizon_segment | 1_10_per_h | 27360 | 0.828 | 0.063 | 0.109 | 3.621 | 4.902 | 0.359 | 1.173 | 0.028 |
| cqr_by_horizon_segment | under_1_per_h | 48384 | 0.933 | 0.002 | 0.065 | 1.479 | 1.879 | 0.131 | 0.413 | 0.133 |

### By borough
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Bronx | 12384 | 0.913 | 0.007 | 0.079 | 1.911 | 2.493 | 0.181 | 0.589 | 0.113 |
| uncalibrated | Brooklyn | 17568 | 0.888 | 0.027 | 0.085 | 2.464 | 3.313 | 0.239 | 0.773 | 0.088 |
| uncalibrated | EWR | 288 | 1.000 | 0.000 | 0.000 | 0.314 | 0.314 | 0.010 | 0.000 | 0.200 |
| uncalibrated | Manhattan | 19872 | 0.857 | 0.051 | 0.092 | 3.060 | 4.092 | 0.299 | 0.977 | 0.057 |
| uncalibrated | Queens | 19872 | 0.915 | 0.012 | 0.073 | 1.871 | 2.415 | 0.171 | 0.545 | 0.115 |
| uncalibrated | Staten Island | 5760 | 0.938 | 0.000 | 0.062 | 0.966 | 1.135 | 0.065 | 0.165 | 0.138 |
| cqr_by_horizon_segment | Bronx | 12384 | 0.913 | 0.007 | 0.079 | 1.911 | 2.493 | 0.181 | 0.589 | 0.113 |
| cqr_by_horizon_segment | Brooklyn | 17568 | 0.888 | 0.027 | 0.085 | 2.464 | 3.313 | 0.239 | 0.773 | 0.088 |
| cqr_by_horizon_segment | EWR | 288 | 1.000 | 0.000 | 0.000 | 0.314 | 0.314 | 0.010 | 0.000 | 0.200 |
| cqr_by_horizon_segment | Manhattan | 19872 | 0.857 | 0.051 | 0.092 | 3.060 | 4.092 | 0.299 | 0.977 | 0.057 |
| cqr_by_horizon_segment | Queens | 19872 | 0.915 | 0.012 | 0.073 | 1.871 | 2.415 | 0.171 | 0.545 | 0.115 |
| cqr_by_horizon_segment | Staten Island | 5760 | 0.938 | 0.000 | 0.062 | 0.966 | 1.135 | 0.065 | 0.165 | 0.138 |

### By service zone
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Airports | 576 | 0.809 | 0.073 | 0.118 | 6.403 | 8.394 | 0.599 | 1.912 | 0.009 |
| uncalibrated | Boro Zone | 59040 | 0.906 | 0.016 | 0.078 | 1.956 | 2.568 | 0.183 | 0.585 | 0.106 |
| uncalibrated | EWR | 288 | 1.000 | 0.000 | 0.000 | 0.314 | 0.314 | 0.010 | 0.000 | 0.200 |
| uncalibrated | Yellow Zone | 15840 | 0.855 | 0.054 | 0.092 | 3.242 | 4.322 | 0.317 | 1.038 | 0.055 |
| cqr_by_horizon_segment | Airports | 576 | 0.809 | 0.073 | 0.118 | 6.403 | 8.394 | 0.599 | 1.912 | 0.009 |
| cqr_by_horizon_segment | Boro Zone | 59040 | 0.906 | 0.016 | 0.078 | 1.956 | 2.568 | 0.183 | 0.585 | 0.106 |
| cqr_by_horizon_segment | EWR | 288 | 1.000 | 0.000 | 0.000 | 0.314 | 0.314 | 0.010 | 0.000 | 0.200 |
| cqr_by_horizon_segment | Yellow Zone | 15840 | 0.855 | 0.054 | 0.092 | 3.242 | 4.322 | 0.317 | 1.038 | 0.055 |

### By hour of day
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | am_peak_6_9 | 12624 | 0.884 | 0.024 | 0.092 | 2.219 | 2.987 | 0.217 | 0.702 | 0.084 |
| uncalibrated | evening_20_23 | 12624 | 0.884 | 0.027 | 0.089 | 2.626 | 3.490 | 0.253 | 0.823 | 0.084 |
| uncalibrated | midday_10_15 | 18936 | 0.888 | 0.030 | 0.082 | 2.403 | 3.081 | 0.224 | 0.727 | 0.088 |
| uncalibrated | night_0_5 | 18936 | 0.925 | 0.018 | 0.057 | 1.602 | 2.103 | 0.144 | 0.446 | 0.125 |
| uncalibrated | pm_peak_16_19 | 12624 | 0.883 | 0.022 | 0.095 | 2.663 | 3.572 | 0.259 | 0.842 | 0.083 |
| cqr_by_horizon_segment | am_peak_6_9 | 12624 | 0.884 | 0.024 | 0.092 | 2.219 | 2.987 | 0.217 | 0.702 | 0.084 |
| cqr_by_horizon_segment | evening_20_23 | 12624 | 0.884 | 0.027 | 0.089 | 2.626 | 3.490 | 0.253 | 0.823 | 0.084 |
| cqr_by_horizon_segment | midday_10_15 | 18936 | 0.888 | 0.030 | 0.082 | 2.403 | 3.081 | 0.224 | 0.727 | 0.088 |
| cqr_by_horizon_segment | night_0_5 | 18936 | 0.925 | 0.018 | 0.057 | 1.602 | 2.103 | 0.144 | 0.446 | 0.125 |
| cqr_by_horizon_segment | pm_peak_16_19 | 12624 | 0.883 | 0.022 | 0.095 | 2.663 | 3.572 | 0.259 | 0.842 | 0.083 |

### Stress periods vs normal days
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | normal | 75744 | 0.895 | 0.024 | 0.081 | 2.253 | 2.971 | 0.214 | 0.688 | 0.095 |
| cqr_by_horizon_segment | normal | 75744 | 0.895 | 0.024 | 0.081 | 2.253 | 2.971 | 0.214 | 0.688 | 0.095 |

## Weekly monitoring (chosen variant: cqr_by_horizon_segment)
| window | n | coverage | coverage_gap | mean_width | pinball | mae | pinball_ratio | max_psi | max_psi_feature | missing_rate | anomaly_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-01-23 | 50496 | 0.893 | 0.093 | 2.346 | 0.225 | 0.724 | 1.036 | 0.201 | city_origin | 0.000 | 0.004 |
| 2023-01-30 | 25248 | 0.899 | 0.099 | 2.066 | 0.192 | 0.615 | 0.884 | 0.252 | city_origin | 0.000 | 0.003 |

## Alerts
| window | kind | value | threshold | severity |
|---|---|---|---|---|
| 2023-01-23 | coverage | 0.093 | 0.050 | alert |
| 2023-01-23 | feature_drift | 0.201 | 0.100 | warn |
| 2023-01-30 | coverage | 0.099 | 0.050 | alert |
| 2023-01-30 | feature_drift | 0.252 | 0.250 | alert |

## Retraining triggers
| kind | fires_at_window | consecutive_windows |
|---|---|---|
| coverage | 2023-01-30 | 2 |

## Largest residual anomalies (top 15 of 283 flagged forecasts, 179 distinct zone-hours; a zone-hour can be flagged at both horizons)
| target_time | zone | zone_name | borough_name | horizon | target | lower | median | upper | anomaly_score | stress |
|---|---|---|---|---|---|---|---|---|---|---|
| 2023-01-29 01:00:00 | 215 | South Jamaica | Queens | 24 | 6.000 | 0.000 | 0.183 | 1.463 | 3.101 | normal |
| 2023-01-26 16:00:00 | 19 | Bellerose | Queens | 1 | 4.000 | 0.000 | 0.000 | 0.977 | 3.023 | normal |
| 2023-01-26 16:00:00 | 19 | Bellerose | Queens | 24 | 4.000 | 0.000 | 0.000 | 0.996 | 3.004 | normal |
| 2023-01-27 01:00:00 | 82 | Elmhurst | Queens | 24 | 7.000 | 0.000 | 0.601 | 1.964 | 2.564 | normal |
| 2023-01-29 01:00:00 | 215 | South Jamaica | Queens | 1 | 6.000 | 0.000 | 0.427 | 1.779 | 2.372 | normal |
| 2023-01-26 17:00:00 | 88 | Financial District South | Manhattan | 1 | 7.000 | 0.000 | 0.841 | 2.243 | 2.120 | normal |
| 2023-01-29 15:00:00 | 6 | Arrochar/Fort Wadsworth | Staten Island | 24 | 3.000 | 0.000 | 0.000 | 0.936 | 2.064 | normal |
| 2023-01-29 15:00:00 | 6 | Arrochar/Fort Wadsworth | Staten Island | 1 | 3.000 | 0.000 | 0.000 | 0.936 | 2.064 | normal |
| 2023-01-30 19:00:00 | 175 | Oakland Gardens | Queens | 24 | 3.000 | 0.000 | 0.000 | 0.975 | 2.025 | normal |
| 2023-01-27 00:00:00 | 113 | Greenwich Village North | Manhattan | 24 | 6.000 | 0.000 | 0.782 | 2.010 | 1.984 | normal |
| 2023-01-29 13:00:00 | 172 | New Dorp/Midland Beach | Staten Island | 24 | 3.000 | 0.000 | 0.000 | 1.005 | 1.984 | normal |
| 2023-01-26 17:00:00 | 88 | Financial District South | Manhattan | 24 | 7.000 | 0.000 | 0.841 | 2.394 | 1.924 | normal |
| 2023-01-31 09:00:00 | 66 | DUMBO/Vinegar Hill | Brooklyn | 24 | 7.000 | 0.000 | 0.896 | 2.395 | 1.923 | normal |
| 2023-01-29 13:00:00 | 172 | New Dorp/Midland Beach | Staten Island | 1 | 3.000 | 0.000 | 0.000 | 1.029 | 1.916 | normal |
| 2023-01-28 00:00:00 | 209 | Seaport | Manhattan | 24 | 4.000 | 0.000 | 0.288 | 1.372 | 1.916 | normal |

Anomalies are candidates for review, not confirmed incidents.

## Wait time (request to pickup, completed trips with valid timestamps)
Crossing rate raw: {'calib': 0.0, 'test': 0.0}
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | all | 37691 | 0.795 | 0.106 | 0.099 | 326.181 | 532.227 | 35.278 | 105.225 | -0.005 |
| cqr_global | all | 37691 | 0.805 | 0.098 | 0.097 | 332.254 | 532.236 | 35.279 | 105.225 | 0.005 |
| cqr_by_license | all | 37691 | 0.806 | 0.097 | 0.097 | 332.286 | 532.231 | 35.278 | 105.225 | 0.006 |

### By platform license
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | HV0003 | 28261 | 0.794 | 0.111 | 0.096 | 299.434 | 455.589 | 30.832 | 93.875 | -0.006 |
| uncalibrated | HV0005 | 9430 | 0.798 | 0.091 | 0.111 | 406.339 | 761.906 | 48.603 | 139.238 | -0.002 |
| cqr_by_license | HV0003 | 28261 | 0.805 | 0.102 | 0.093 | 306.181 | 455.578 | 30.832 | 93.875 | 0.005 |
| cqr_by_license | HV0005 | 9430 | 0.806 | 0.084 | 0.110 | 410.522 | 761.955 | 48.605 | 139.238 | 0.006 |

### By borough
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Bronx | 4546 | 0.807 | 0.098 | 0.095 | 318.868 | 523.102 | 34.402 | 101.789 | 0.007 |
| uncalibrated | Brooklyn | 9747 | 0.797 | 0.103 | 0.100 | 327.045 | 524.239 | 34.839 | 104.188 | -0.003 |
| uncalibrated | Manhattan | 15690 | 0.791 | 0.109 | 0.100 | 320.317 | 512.660 | 34.251 | 102.972 | -0.009 |
| uncalibrated | Queens | 7245 | 0.792 | 0.108 | 0.099 | 339.636 | 587.995 | 38.357 | 112.544 | -0.008 |
| uncalibrated | Staten Island | 463 | 0.795 | 0.089 | 0.117 | 367.947 | 580.437 | 39.779 | 122.587 | -0.005 |
| cqr_by_license | Bronx | 4546 | 0.819 | 0.089 | 0.093 | 324.978 | 523.526 | 34.416 | 101.789 | 0.019 |
| cqr_by_license | Brooklyn | 9747 | 0.808 | 0.094 | 0.098 | 333.080 | 524.300 | 34.841 | 104.188 | 0.008 |
| cqr_by_license | Manhattan | 15690 | 0.802 | 0.100 | 0.097 | 326.499 | 512.544 | 34.247 | 102.972 | 0.002 |
| cqr_by_license | Queens | 7245 | 0.800 | 0.102 | 0.098 | 345.676 | 587.916 | 38.355 | 112.544 | 0.000 |
| cqr_by_license | Staten Island | 463 | 0.810 | 0.078 | 0.112 | 373.941 | 580.455 | 39.780 | 122.587 | 0.010 |

### Stress periods
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | normal | 37691 | 0.795 | 0.106 | 0.099 | 326.181 | 532.227 | 35.278 | 105.225 | -0.005 |
| cqr_by_license | normal | 37691 | 0.806 | 0.097 | 0.097 | 332.286 | 532.231 | 35.278 | 105.225 | 0.006 |

Wait times exist only for completed trips: riders who gave up are absent, so these
distributions are conditional on completion and likely biased low when service is scarce.
