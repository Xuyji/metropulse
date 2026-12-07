# MetroPulse observability report: profile `pilot`

**Provenance: actual** (public TLC HVFHV records; historical replay, not a live feed).
Coverage numbers below are *observed* on a later test period. No coverage guarantee is
claimed: conformal guarantees assume exchangeability, which hourly demand under drift violates.

## Model version
- model_version `bb4d46f65f69` (hash of model config, feature lists, library versions)
- lightgbm 4.7.0, python 3.12.1, metropulse 0.0.1
- splits by target date: train <= 2024-10-31 < calib <= 2024-11-30 < test
- rows (demand): {'train': 1154833, 'calib': 378194, 'test': 1136160}; rows (wait trips): {'train': 578620, 'calib': 197557, 'test': 601694}
- run time 94.9 s (demand fit 33.0 s)

## Data quality
- input trips 139167973, rejected 5361 (unknown pickup zone or hour); warehouse build 48.7 s
- panel zone-hours with missing data: 0; DST-labeled zone-hours excluded from modeling: 263

| month | input_rows | accepted_rows | rej_missing_pickup_time | rej_invalid_pickup_zone | rej_pickup_outside_file_month | dropoff_before_pickup | missing_request_time | pickup_before_request | wait_over_1h | missing_on_scene_time | trip_time_mismatch_5min | invalid_dropoff_zone | nonpositive_miles | miles_over_100 | trip_over_6h | negative_fare |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024-08 | 19128392 | 19127602 | 0 | 790 | 0 | 0 | 0 | 179348 | 1146 | 5003107 | 0 | 810146 | 2594 | 2706 | 44 | 334 |
| 2024-09 | 19209788 | 19209045 | 0 | 743 | 0 | 0 | 0 | 184125 | 1282 | 4571854 | 0 | 847552 | 2991 | 1532 | 26 | 477 |
| 2024-10 | 20028282 | 20027493 | 0 | 789 | 0 | 0 | 0 | 205648 | 514 | 4868965 | 0 | 896927 | 2913 | 1613 | 30 | 1797 |
| 2024-11 | 19987533 | 19986733 | 0 | 800 | 0 | 9653 | 0 | 203153 | 415 | 4846462 | 9832 | 849828 | 2869 | 1486 | 21 | 2257 |
| 2024-12 | 21068851 | 21068094 | 0 | 757 | 0 | 0 | 0 | 251265 | 1124 | 5121638 | 1 | 928674 | 3218 | 1668 | 26 | 2010 |
| 2025-01 | 20405666 | 20404893 | 0 | 773 | 0 | 0 | 0 | 199788 | 710 | 5035135 | 0 | 815255 | 2606 | 1480 | 18 | 2427 |
| 2025-02 | 19339461 | 19338752 | 0 | 709 | 0 | 0 | 0 | 193755 | 380 | 4906388 | 66 | 804430 | 2469 | 1279 | 20 | 518 |

## Demand forecast: calibrated vs uncalibrated (test period)
Raw quantile crossing rate before correction: calib 0.0028, test 0.0031 (fixed by monotone rearrangement).
Point forecast on the same 1136160 test rows: model median MAE 15.626 vs seasonal naive (same hour last week) 21.450 (0 rows lacked a seasonal value).

| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | all | 1136160 | 0.731 | 0.152 | 0.118 | 41.989 | 74.974 | 5.103 | 15.626 | -0.069 |
| cqr_global | all | 1136160 | 0.806 | 0.096 | 0.098 | 44.299 | 74.715 | 5.095 | 15.626 | 0.006 |
| cqr_by_horizon_segment | all | 1136160 | 0.811 | 0.094 | 0.095 | 46.213 | 74.442 | 5.086 | 15.626 | 0.011 |

### By horizon
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | 1 | 568080 | 0.737 | 0.150 | 0.114 | 40.964 | 69.906 | 4.808 | 14.868 | -0.063 |
| uncalibrated | 24 | 568080 | 0.724 | 0.154 | 0.122 | 43.013 | 80.043 | 5.399 | 16.384 | -0.076 |
| cqr_by_horizon_segment | 1 | 568080 | 0.808 | 0.097 | 0.095 | 44.255 | 69.523 | 4.795 | 14.868 | 0.008 |
| cqr_by_horizon_segment | 24 | 568080 | 0.814 | 0.090 | 0.096 | 48.170 | 79.360 | 5.376 | 16.384 | 0.014 |

### By volume segment (zone mean trips/hour in training)
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | 10_50_per_h | 241920 | 0.777 | 0.112 | 0.112 | 17.518 | 26.756 | 1.865 | 5.836 | -0.023 |
| uncalibrated | 1_10_per_h | 86400 | 0.771 | 0.132 | 0.096 | 5.158 | 7.323 | 0.517 | 1.640 | -0.029 |
| uncalibrated | over_50_per_h | 773280 | 0.740 | 0.134 | 0.126 | 55.625 | 100.951 | 6.856 | 20.946 | -0.060 |
| uncalibrated | under_1_per_h | 34560 | 0.097 | 0.881 | 0.022 | 0.233 | 0.402 | 0.027 | 0.081 | -0.703 |
| cqr_by_horizon_segment | 10_50_per_h | 241920 | 0.810 | 0.092 | 0.098 | 18.523 | 26.720 | 1.863 | 5.836 | 0.010 |
| cqr_by_horizon_segment | 1_10_per_h | 86400 | 0.807 | 0.097 | 0.096 | 5.174 | 7.320 | 0.517 | 1.640 | 0.007 |
| cqr_by_horizon_segment | over_50_per_h | 773280 | 0.804 | 0.098 | 0.098 | 61.516 | 100.180 | 6.830 | 20.946 | 0.004 |
| cqr_by_horizon_segment | under_1_per_h | 34560 | 0.968 | 0.011 | 0.022 | 0.233 | 0.402 | 0.027 | 0.081 | 0.168 |

### By borough
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Bronx | 185760 | 0.741 | 0.137 | 0.121 | 31.133 | 50.847 | 3.512 | 10.900 | -0.059 |
| uncalibrated | Brooklyn | 263520 | 0.757 | 0.123 | 0.120 | 47.407 | 83.397 | 5.635 | 17.129 | -0.043 |
| uncalibrated | EWR | 4320 | 0.000 | 0.999 | 0.001 | 0.004 | 0.018 | 0.001 | 0.001 | -0.800 |
| uncalibrated | Manhattan | 298080 | 0.690 | 0.191 | 0.119 | 60.856 | 113.670 | 7.731 | 23.654 | -0.110 |
| uncalibrated | Queens | 298080 | 0.749 | 0.134 | 0.117 | 34.258 | 61.273 | 4.172 | 12.778 | -0.051 |
| uncalibrated | Staten Island | 86400 | 0.739 | 0.151 | 0.109 | 12.479 | 18.673 | 1.308 | 4.112 | -0.061 |
| cqr_by_horizon_segment | Bronx | 185760 | 0.833 | 0.077 | 0.090 | 36.000 | 50.784 | 3.509 | 10.900 | 0.033 |
| cqr_by_horizon_segment | Brooklyn | 263520 | 0.812 | 0.091 | 0.097 | 51.983 | 83.066 | 5.624 | 17.129 | 0.012 |
| cqr_by_horizon_segment | EWR | 4320 | 0.999 | 0.000 | 0.001 | 0.004 | 0.018 | 0.001 | 0.001 | 0.199 |
| cqr_by_horizon_segment | Manhattan | 298080 | 0.781 | 0.119 | 0.100 | 65.867 | 112.215 | 7.683 | 23.654 | -0.019 |
| cqr_by_horizon_segment | Queens | 298080 | 0.820 | 0.086 | 0.094 | 37.978 | 61.015 | 4.164 | 12.778 | 0.020 |
| cqr_by_horizon_segment | Staten Island | 86400 | 0.823 | 0.082 | 0.095 | 13.481 | 18.729 | 1.310 | 4.112 | 0.023 |

### By service zone
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Airports | 8640 | 0.673 | 0.160 | 0.167 | 230.243 | 497.482 | 33.539 | 101.735 | -0.127 |
| uncalibrated | Boro Zone | 885600 | 0.749 | 0.133 | 0.118 | 33.853 | 57.918 | 3.948 | 12.102 | -0.051 |
| uncalibrated | EWR | 4320 | 0.000 | 0.999 | 0.001 | 0.004 | 0.018 | 0.001 | 0.001 | -0.800 |
| uncalibrated | Yellow Zone | 237600 | 0.677 | 0.205 | 0.118 | 66.229 | 124.546 | 8.470 | 25.914 | -0.123 |
| cqr_by_horizon_segment | Airports | 8640 | 0.700 | 0.142 | 0.158 | 236.023 | 494.067 | 33.425 | 101.735 | -0.100 |
| cqr_by_horizon_segment | Boro Zone | 885600 | 0.820 | 0.086 | 0.094 | 37.827 | 57.705 | 3.941 | 12.102 | 0.020 |
| cqr_by_horizon_segment | EWR | 4320 | 0.999 | 0.000 | 0.001 | 0.004 | 0.018 | 0.001 | 0.001 | 0.199 |
| cqr_by_horizon_segment | Yellow Zone | 237600 | 0.778 | 0.122 | 0.100 | 71.408 | 122.917 | 8.416 | 25.914 | -0.022 |

### By hour of day
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | am_peak_6_9 | 189360 | 0.716 | 0.149 | 0.135 | 41.890 | 73.290 | 5.064 | 15.729 | -0.084 |
| uncalibrated | evening_20_23 | 189360 | 0.728 | 0.164 | 0.108 | 55.927 | 107.111 | 7.194 | 21.740 | -0.072 |
| uncalibrated | midday_10_15 | 284040 | 0.744 | 0.133 | 0.123 | 38.425 | 61.860 | 4.296 | 13.402 | -0.056 |
| uncalibrated | night_0_5 | 284040 | 0.721 | 0.173 | 0.107 | 31.059 | 62.227 | 4.115 | 12.245 | -0.079 |
| uncalibrated | pm_peak_16_19 | 189360 | 0.742 | 0.138 | 0.120 | 49.889 | 83.313 | 5.747 | 17.816 | -0.058 |
| cqr_by_horizon_segment | am_peak_6_9 | 189360 | 0.791 | 0.097 | 0.112 | 46.117 | 72.302 | 5.032 | 15.729 | -0.009 |
| cqr_by_horizon_segment | evening_20_23 | 189360 | 0.796 | 0.111 | 0.093 | 60.153 | 106.318 | 7.167 | 21.740 | -0.004 |
| cqr_by_horizon_segment | midday_10_15 | 284040 | 0.818 | 0.083 | 0.100 | 42.651 | 61.570 | 4.286 | 13.402 | 0.018 |
| cqr_by_horizon_segment | night_0_5 | 284040 | 0.829 | 0.093 | 0.078 | 35.275 | 61.884 | 4.104 | 12.245 | 0.029 |
| cqr_by_horizon_segment | pm_peak_16_19 | 189360 | 0.808 | 0.090 | 0.102 | 54.116 | 82.849 | 5.731 | 17.816 | 0.008 |

### Stress periods vs normal days
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | congestion_pricing_launch | 176736 | 0.728 | 0.160 | 0.113 | 43.111 | 72.092 | 5.017 | 15.683 | -0.072 |
| uncalibrated | normal | 807936 | 0.760 | 0.123 | 0.116 | 40.995 | 63.344 | 4.401 | 13.739 | -0.040 |
| uncalibrated | year_end_holidays_2024 | 151488 | 0.575 | 0.293 | 0.132 | 45.976 | 140.367 | 8.949 | 25.623 | -0.225 |
| cqr_by_horizon_segment | congestion_pricing_launch | 176736 | 0.810 | 0.097 | 0.092 | 47.336 | 71.555 | 4.999 | 15.683 | 0.010 |
| cqr_by_horizon_segment | normal | 807936 | 0.840 | 0.068 | 0.092 | 45.219 | 63.591 | 4.410 | 13.739 | 0.040 |
| cqr_by_horizon_segment | year_end_holidays_2024 | 151488 | 0.655 | 0.230 | 0.116 | 50.201 | 135.681 | 8.793 | 25.623 | -0.145 |

## Weekly monitoring (chosen variant: cqr_by_horizon_segment)
| window | n | coverage | coverage_gap | mean_width | pinball | mae | pinball_ratio | max_psi | max_psi_feature | missing_rate | anomaly_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024-11-25 | 12624 | 0.819 | 0.019 | 44.419 | 5.060 | 15.524 | 1.024 | 0.063 | city_origin | 0.000 | 0.002 |
| 2024-12-02 | 88368 | 0.824 | 0.024 | 49.287 | 5.665 | 18.214 | 1.145 | 0.260 | city_origin | 0.000 | 0.003 |
| 2024-12-09 | 88368 | 0.842 | 0.042 | 45.951 | 4.556 | 13.964 | 0.918 | 0.526 | city_origin | 0.000 | 0.004 |
| 2024-12-16 | 88368 | 0.825 | 0.025 | 45.108 | 4.510 | 14.302 | 0.912 | 0.411 | city_origin | 0.000 | 0.002 |
| 2024-12-23 | 88368 | 0.615 | -0.185 | 48.048 | 8.246 | 24.371 | 1.704 | 0.328 | city_origin | 0.000 | 0.016 |
| 2024-12-30 | 88368 | 0.747 | -0.053 | 53.545 | 7.973 | 22.885 | 1.625 | 0.204 | city_origin | 0.000 | 0.023 |
| 2025-01-06 | 88368 | 0.788 | -0.012 | 49.708 | 5.632 | 17.760 | 1.145 | 0.078 | city_origin | 0.000 | 0.002 |
| 2025-01-13 | 88368 | 0.832 | 0.032 | 44.551 | 4.407 | 13.722 | 0.890 | 0.220 | city_origin | 0.000 | 0.002 |
| 2025-01-20 | 88368 | 0.813 | 0.013 | 46.273 | 4.989 | 15.590 | 1.011 | 0.278 | city_origin | 0.000 | 0.003 |
| 2025-01-27 | 88368 | 0.854 | 0.054 | 44.141 | 3.929 | 12.151 | 0.790 | 0.132 | city_origin | 0.000 | 0.002 |
| 2025-02-03 | 88368 | 0.853 | 0.053 | 42.945 | 4.038 | 12.391 | 0.812 | 0.190 | city_origin | 0.000 | 0.003 |
| 2025-02-10 | 88368 | 0.847 | 0.047 | 43.897 | 4.035 | 12.497 | 0.812 | 0.277 | city_origin | 0.000 | 0.003 |
| 2025-02-17 | 88368 | 0.859 | 0.059 | 44.752 | 4.000 | 12.421 | 0.802 | 0.204 | city_origin | 0.000 | 0.002 |
| 2025-02-24 | 63120 | 0.851 | 0.051 | 41.455 | 3.760 | 11.788 | 0.756 | 0.223 | city_origin | 0.000 | 0.002 |

## Alerts
| window | kind | value | threshold | severity |
|---|---|---|---|---|
| 2024-12-02 | feature_drift | 0.260 | 0.250 | alert |
| 2024-12-09 | feature_drift | 0.526 | 0.250 | alert |
| 2024-12-16 | feature_drift | 0.411 | 0.250 | alert |
| 2024-12-23 | coverage | -0.185 | 0.050 | alert |
| 2024-12-23 | pinball_degradation | 0.704 | 0.200 | alert |
| 2024-12-23 | feature_drift | 0.328 | 0.250 | alert |
| 2024-12-30 | coverage | -0.053 | 0.050 | alert |
| 2024-12-30 | pinball_degradation | 0.625 | 0.200 | alert |
| 2024-12-30 | feature_drift | 0.204 | 0.100 | warn |
| 2025-01-13 | feature_drift | 0.220 | 0.100 | warn |
| 2025-01-20 | feature_drift | 0.278 | 0.250 | alert |
| 2025-01-27 | coverage | 0.054 | 0.050 | alert |
| 2025-01-27 | feature_drift | 0.132 | 0.100 | warn |
| 2025-02-03 | coverage | 0.053 | 0.050 | alert |
| 2025-02-03 | feature_drift | 0.190 | 0.100 | warn |
| 2025-02-10 | feature_drift | 0.277 | 0.250 | alert |
| 2025-02-17 | coverage | 0.059 | 0.050 | alert |
| 2025-02-17 | feature_drift | 0.204 | 0.100 | warn |
| 2025-02-24 | coverage | 0.051 | 0.050 | alert |
| 2025-02-24 | feature_drift | 0.223 | 0.100 | warn |

## Retraining triggers
| kind | fires_at_window | consecutive_windows |
|---|---|---|
| coverage | 2024-12-30 | 2 |
| feature_drift | 2024-12-09 | 2 |
| pinball_degradation | 2024-12-30 | 2 |

## Largest residual anomalies (top 15 of 5843 flagged forecasts, 4732 distinct zone-hours; a zone-hour can be flagged at both horizons)
| target_time | zone | zone_name | borough_name | horizon | target | lower | median | upper | anomaly_score | stress |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01-01 02:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 447.000 | 0.000 | 1.252 | 4.335 | 102.124 | year_end_holidays_2024 |
| 2025-01-01 03:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 266.000 | 0.000 | 1.582 | 4.883 | 53.470 | year_end_holidays_2024 |
| 2025-02-22 05:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 222.000 | 0.000 | 1.994 | 6.192 | 34.853 | normal |
| 2025-02-22 04:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 194.000 | 0.000 | 1.897 | 6.312 | 29.734 | normal |
| 2025-01-01 03:00:00 | 112 | Greenpoint | Brooklyn | 24 | 682.000 | 33.180 | 53.190 | 57.403 | 25.785 | year_end_holidays_2024 |
| 2024-12-28 05:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 130.000 | 0.000 | 2.105 | 6.147 | 20.149 | year_end_holidays_2024 |
| 2025-01-01 03:00:00 | 255 | Williamsburg (North Side) | Brooklyn | 24 | 893.000 | 32.994 | 48.683 | 74.545 | 19.698 | year_end_holidays_2024 |
| 2025-01-01 03:00:00 | 256 | Williamsburg (South Side) | Brooklyn | 24 | 847.000 | 45.510 | 66.619 | 84.483 | 19.565 | year_end_holidays_2024 |
| 2025-01-01 02:00:00 | 112 | Greenpoint | Brooklyn | 24 | 809.000 | 45.348 | 69.196 | 82.983 | 19.291 | year_end_holidays_2024 |
| 2025-01-01 01:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 190.000 | 0.306 | 4.233 | 9.795 | 18.991 | year_end_holidays_2024 |
| 2024-12-28 04:00:00 | 34 | Brooklyn Navy Yard | Brooklyn | 24 | 132.000 | 0.000 | 2.032 | 6.661 | 18.816 | year_end_holidays_2024 |
| 2025-01-01 03:00:00 | 25 | Boerum Hill | Brooklyn | 24 | 368.000 | 20.894 | 31.330 | 40.634 | 16.583 | year_end_holidays_2024 |
| 2025-01-01 02:00:00 | 97 | Fort Greene | Brooklyn | 24 | 481.000 | 23.976 | 35.135 | 50.286 | 16.371 | year_end_holidays_2024 |
| 2025-01-01 03:00:00 | 80 | East Williamsburg | Brooklyn | 24 | 1025.000 | 41.052 | 63.858 | 98.472 | 16.136 | year_end_holidays_2024 |
| 2025-01-01 02:00:00 | 255 | Williamsburg (North Side) | Brooklyn | 24 | 1004.000 | 51.250 | 72.342 | 109.325 | 15.405 | year_end_holidays_2024 |

Anomalies are candidates for review, not confirmed incidents.

## Wait time (request to pickup, completed trips with valid timestamps)
Crossing rate raw: {'calib': 0.0, 'test': 0.0}
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | all | 601694 | 0.785 | 0.100 | 0.115 | 347.454 | 585.722 | 39.244 | 118.320 | -0.015 |
| cqr_global | all | 601694 | 0.797 | 0.091 | 0.112 | 355.400 | 585.359 | 39.232 | 118.320 | -0.003 |
| cqr_by_license | all | 601694 | 0.797 | 0.092 | 0.112 | 355.327 | 585.325 | 39.231 | 118.320 | -0.003 |

### By platform license
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | HV0003 | 453387 | 0.782 | 0.089 | 0.129 | 329.257 | 592.399 | 39.367 | 117.722 | -0.018 |
| uncalibrated | HV0005 | 148307 | 0.792 | 0.136 | 0.071 | 403.082 | 565.311 | 38.868 | 120.147 | -0.008 |
| cqr_by_license | HV0003 | 453387 | 0.797 | 0.078 | 0.125 | 339.004 | 591.893 | 39.350 | 117.722 | -0.003 |
| cqr_by_license | HV0005 | 148307 | 0.796 | 0.133 | 0.071 | 405.226 | 565.247 | 38.866 | 120.147 | -0.004 |

### By borough
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | Bronx | 76301 | 0.777 | 0.095 | 0.128 | 332.872 | 600.248 | 39.778 | 118.621 | -0.023 |
| uncalibrated | Brooklyn | 160361 | 0.785 | 0.098 | 0.117 | 331.061 | 564.242 | 37.677 | 113.213 | -0.015 |
| uncalibrated | Manhattan | 228912 | 0.794 | 0.103 | 0.103 | 348.549 | 554.552 | 37.397 | 113.473 | -0.006 |
| uncalibrated | Queens | 127083 | 0.773 | 0.102 | 0.124 | 369.822 | 645.238 | 43.246 | 130.426 | -0.027 |
| uncalibrated | Staten Island | 9037 | 0.752 | 0.098 | 0.150 | 419.132 | 796.881 | 53.049 | 158.915 | -0.048 |
| cqr_by_license | Bronx | 76301 | 0.790 | 0.086 | 0.124 | 341.079 | 599.525 | 39.754 | 118.621 | -0.010 |
| cqr_by_license | Brooklyn | 160361 | 0.797 | 0.090 | 0.114 | 338.853 | 563.798 | 37.662 | 113.213 | -0.003 |
| cqr_by_license | Manhattan | 228912 | 0.807 | 0.094 | 0.100 | 356.314 | 554.552 | 37.397 | 113.473 | 0.007 |
| cqr_by_license | Queens | 127083 | 0.786 | 0.094 | 0.120 | 377.772 | 644.494 | 43.221 | 130.426 | -0.014 |
| cqr_by_license | Staten Island | 9037 | 0.761 | 0.092 | 0.147 | 427.308 | 794.871 | 52.982 | 158.915 | -0.039 |

### Stress periods
| variant | slice | n | coverage | below | above | mean_width | interval_score | pinball | mae | coverage_gap |
|---|---|---|---|---|---|---|---|---|---|---|
| uncalibrated | congestion_pricing_launch | 91507 | 0.796 | 0.106 | 0.099 | 328.336 | 523.075 | 34.973 | 105.223 | -0.004 |
| uncalibrated | normal | 437068 | 0.785 | 0.100 | 0.115 | 348.864 | 586.910 | 39.356 | 118.757 | -0.015 |
| uncalibrated | year_end_holidays_2024 | 73119 | 0.770 | 0.096 | 0.134 | 362.946 | 657.028 | 43.917 | 132.097 | -0.030 |
| cqr_by_license | congestion_pricing_launch | 91507 | 0.809 | 0.096 | 0.096 | 336.206 | 523.240 | 34.979 | 105.223 | 0.009 |
| cqr_by_license | normal | 437068 | 0.797 | 0.091 | 0.112 | 356.748 | 586.514 | 39.343 | 118.757 | -0.003 |
| cqr_by_license | year_end_holidays_2024 | 73119 | 0.782 | 0.088 | 0.130 | 370.758 | 655.921 | 43.880 | 132.097 | -0.018 |

Wait times exist only for completed trips: riders who gave up are absent, so these
distributions are conditional on completion and likely biased low when service is scarce.
