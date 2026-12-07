# Forecasting study results: profile `study` (generated, actual)

Data fingerprint `753f6eb6bb98`. All numbers below are produced by
`metropulse --profile study research`; see docs/research_report.md for interpretation.

## Development-period EDA summary
| statistic | value |
|---|---|
| dev_hours | 17544.000 |
| dev_trips | 471819285.000 |
| missing_zone_hours | 0.000 |
| dst_zone_hours | 1052.000 |
| zones_mean_under_1_per_h | 9.000 |
| zones_never_any_trip | 2.000 |
| median_zone_hour_of_week_r2 | 0.806 |
| median_dispersion_index_active_zones | 3.691 |
| acf_city_lag24 | 0.807 |
| acf_city_lag168 | 0.927 |
| median_zone_acf_1 | 0.825 |
| median_zone_acf_24 | 0.736 |
| median_zone_acf_168 | 0.842 |

## Tuning (tuning folds only)
Best trial 1: `{"objective": "tweedie", "learning_rate": 0.1, "num_leaves": 255, "min_data_in_leaf": 1000, "feature_fraction": 0.9, "lambda_l2": 1.0, "tweedie_variance_power": 1.5}`
| trial | mean_mae | sd_mae | mean_rounds | params |
|---|---|---|---|---|
| 0 | 12.357 | 0.027 | 1000.000 | {"objective": "regression", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 20} |
| 1 | 11.886 | 0.119 | 932.333 | {"objective": "tweedie", "learning_rate": 0.1, "num_leaves": 255, "min_data_in_leaf": 1000, "feature_fraction": 0.9, "lambda_l2": 1.0, "tweedie_variance_power": 1.5} |
| 2 | 12.040 | 0.089 | 917.000 | {"objective": "regression", "learning_rate": 0.1, "num_leaves": 255, "min_data_in_leaf": 1000, "feature_fraction": 0.7, "lambda_l2": 10.0} |
| 3 | 12.354 | 0.047 | 999.333 | {"objective": "regression", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 1000, "feature_fraction": 1.0, "lambda_l2": 1.0} |
| 4 | 12.393 | 0.025 | 1000.000 | {"objective": "poisson", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.7, "lambda_l2": 10.0} |
| 5 | 12.651 | 0.027 | 999.667 | {"objective": "tweedie", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 1.0, "lambda_l2": 1.0, "tweedie_variance_power": 1.35} |
| 6 | 12.331 | 0.029 | 999.667 | {"objective": "tweedie", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 1000, "feature_fraction": 0.9, "lambda_l2": 1.0, "tweedie_variance_power": 1.35} |
| 7 | 12.413 | 0.020 | 1000.000 | {"objective": "tweedie", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.9, "lambda_l2": 1.0, "tweedie_variance_power": 1.2} |

## Rolling-origin CV (selection folds)
### By horizon
| horizon | model | n | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|---|---|
| 1 | seasonal_naive | 530208.000 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |
| 1 | hist_median_4wk | 530208.000 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |
| 1 | poisson_glm | 530208.000 | 13.645 | 25.595 | 0.133 | 0.190 | 3.595 | 0.000 |
| 1 | negbin_glm | 530208.000 | 13.710 | 26.163 | 0.133 | 0.850 | 3.633 | 0.000 |
| 1 | lgb_default | 530208.000 | 11.312 | 21.053 | 0.110 | -0.157 | 2.670 | 0.002 |
| 1 | lgb_tuned | 530208.000 | 10.561 | 20.205 | 0.103 | -0.315 | 2.206 | 0.000 |
| 6 | seasonal_naive | 530208.000 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |
| 6 | hist_median_4wk | 530208.000 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |
| 6 | poisson_glm | 530208.000 | 15.017 | 30.526 | 0.146 | 0.315 | 4.698 | 0.000 |
| 6 | negbin_glm | 530208.000 | 15.188 | 31.133 | 0.148 | 1.090 | 4.791 | 0.000 |
| 6 | lgb_default | 530208.000 | 13.257 | 26.079 | 0.129 | -0.077 | 3.662 | 0.001 |
| 6 | lgb_tuned | 530208.000 | 12.467 | 25.071 | 0.121 | -0.400 | 3.192 | 0.000 |
| 24 | seasonal_naive | 530208.000 | 18.688 | 40.240 | 0.182 | 0.828 | 8.185 | 0.009 |
| 24 | hist_median_4wk | 530208.000 | 15.070 | 32.448 | 0.146 | 0.019 | 5.151 | 0.004 |
| 24 | poisson_glm | 530208.000 | 14.566 | 29.624 | 0.142 | 0.346 | 4.432 | 0.000 |
| 24 | negbin_glm | 530208.000 | 14.671 | 29.943 | 0.143 | 0.991 | 4.482 | 0.000 |
| 24 | lgb_default | 530208.000 | 13.116 | 25.987 | 0.127 | -0.049 | 3.642 | 0.001 |
| 24 | lgb_tuned | 530208.000 | 12.428 | 25.196 | 0.121 | -0.373 | 3.219 | 0.000 |

### Comparisons (ratio of summed absolute errors, 95% block-bootstrap CI)
| horizon | model | reference | ratio | ci_low | ci_high | days |
|---|---|---|---|---|---|---|
| all | hist_median_4wk | seasonal_naive | 0.806 | 0.704 | 0.892 | 84.000 |
| all | poisson_glm | seasonal_naive | 0.771 | 0.712 | 0.837 | 84.000 |
| all | negbin_glm | seasonal_naive | 0.777 | 0.713 | 0.842 | 84.000 |
| all | lgb_default | seasonal_naive | 0.672 | 0.610 | 0.751 | 84.000 |
| all | lgb_tuned | seasonal_naive | 0.632 | 0.567 | 0.716 | 84.000 |
| all | seasonal_naive | hist_median_4wk | 1.240 | 1.121 | 1.420 | 84.000 |
| all | poisson_glm | hist_median_4wk | 0.956 | 0.887 | 1.030 | 84.000 |
| all | negbin_glm | hist_median_4wk | 0.964 | 0.906 | 1.026 | 84.000 |
| all | lgb_default | hist_median_4wk | 0.834 | 0.749 | 0.911 | 84.000 |
| all | lgb_tuned | hist_median_4wk | 0.784 | 0.694 | 0.866 | 84.000 |
| all | lgb_tuned | negbin_glm | 0.814 | 0.763 | 0.863 | 84.000 |
| all | lgb_tuned | poisson_glm | 0.820 | 0.777 | 0.864 | 84.000 |
| all | lgb_tuned | lgb_default | 0.941 | 0.925 | 0.956 | 84.000 |
| 1 | hist_median_4wk | seasonal_naive | 0.806 | 0.707 | 0.889 | 84.000 |
| 1 | poisson_glm | seasonal_naive | 0.730 | 0.674 | 0.807 | 84.000 |
| 1 | negbin_glm | seasonal_naive | 0.734 | 0.678 | 0.803 | 84.000 |
| 1 | lgb_default | seasonal_naive | 0.605 | 0.548 | 0.681 | 84.000 |
| 1 | lgb_tuned | seasonal_naive | 0.565 | 0.502 | 0.648 | 84.000 |
| 1 | seasonal_naive | hist_median_4wk | 1.240 | 1.125 | 1.415 | 84.000 |
| 1 | poisson_glm | hist_median_4wk | 0.905 | 0.808 | 1.000 | 84.000 |
| 1 | negbin_glm | hist_median_4wk | 0.910 | 0.826 | 0.992 | 84.000 |
| 1 | lgb_default | hist_median_4wk | 0.751 | 0.664 | 0.829 | 84.000 |
| 1 | lgb_tuned | hist_median_4wk | 0.701 | 0.605 | 0.787 | 84.000 |
| 1 | lgb_tuned | negbin_glm | 0.770 | 0.728 | 0.812 | 84.000 |
| 1 | lgb_tuned | poisson_glm | 0.774 | 0.740 | 0.808 | 84.000 |
| 1 | lgb_tuned | lgb_default | 0.934 | 0.911 | 0.954 | 84.000 |
| 6 | hist_median_4wk | seasonal_naive | 0.806 | 0.707 | 0.889 | 84.000 |
| 6 | poisson_glm | seasonal_naive | 0.804 | 0.742 | 0.868 | 84.000 |
| 6 | negbin_glm | seasonal_naive | 0.813 | 0.742 | 0.877 | 84.000 |
| 6 | lgb_default | seasonal_naive | 0.709 | 0.649 | 0.788 | 84.000 |
| 6 | lgb_tuned | seasonal_naive | 0.667 | 0.603 | 0.753 | 84.000 |
| 6 | seasonal_naive | hist_median_4wk | 1.240 | 1.125 | 1.415 | 84.000 |
| 6 | poisson_glm | hist_median_4wk | 0.996 | 0.939 | 1.061 | 84.000 |
| 6 | negbin_glm | hist_median_4wk | 1.008 | 0.964 | 1.058 | 84.000 |
| 6 | lgb_default | hist_median_4wk | 0.880 | 0.791 | 0.961 | 84.000 |
| 6 | lgb_tuned | hist_median_4wk | 0.827 | 0.734 | 0.912 | 84.000 |
| 6 | lgb_tuned | negbin_glm | 0.821 | 0.759 | 0.880 | 84.000 |
| 6 | lgb_tuned | poisson_glm | 0.830 | 0.778 | 0.882 | 84.000 |
| 6 | lgb_tuned | lgb_default | 0.940 | 0.925 | 0.956 | 84.000 |
| 24 | hist_median_4wk | seasonal_naive | 0.806 | 0.707 | 0.889 | 84.000 |
| 24 | poisson_glm | seasonal_naive | 0.779 | 0.717 | 0.842 | 84.000 |
| 24 | negbin_glm | seasonal_naive | 0.785 | 0.718 | 0.850 | 84.000 |
| 24 | lgb_default | seasonal_naive | 0.702 | 0.639 | 0.779 | 84.000 |
| 24 | lgb_tuned | seasonal_naive | 0.665 | 0.600 | 0.745 | 84.000 |
| 24 | seasonal_naive | hist_median_4wk | 1.240 | 1.125 | 1.415 | 84.000 |
| 24 | poisson_glm | hist_median_4wk | 0.967 | 0.909 | 1.031 | 84.000 |
| 24 | negbin_glm | hist_median_4wk | 0.974 | 0.925 | 1.027 | 84.000 |
| 24 | lgb_default | hist_median_4wk | 0.870 | 0.792 | 0.944 | 84.000 |
| 24 | lgb_tuned | hist_median_4wk | 0.825 | 0.743 | 0.901 | 84.000 |
| 24 | lgb_tuned | negbin_glm | 0.847 | 0.796 | 0.898 | 84.000 |
| 24 | lgb_tuned | poisson_glm | 0.853 | 0.807 | 0.902 | 84.000 |
| 24 | lgb_tuned | lgb_default | 0.948 | 0.937 | 0.959 | 84.000 |

### MASE (per zone, weekly seasonal scale from each fold's training window)
| horizon | model | mase_median | zones_undefined |
|---|---|---|---|
| 1 | hist_median_4wk | 0.798 | 2.000 |
| 1 | lgb_default | 0.676 | 2.000 |
| 1 | lgb_tuned | 0.627 | 2.000 |
| 1 | negbin_glm | 0.772 | 2.000 |
| 1 | poisson_glm | 0.780 | 2.000 |
| 1 | seasonal_naive | 1.016 | 2.000 |
| 6 | hist_median_4wk | 0.798 | 2.000 |
| 6 | lgb_default | 0.754 | 2.000 |
| 6 | lgb_tuned | 0.703 | 2.000 |
| 6 | negbin_glm | 0.819 | 2.000 |
| 6 | poisson_glm | 0.813 | 2.000 |
| 6 | seasonal_naive | 1.016 | 2.000 |
| 24 | hist_median_4wk | 0.798 | 2.000 |
| 24 | lgb_default | 0.740 | 2.000 |
| 24 | lgb_tuned | 0.693 | 2.000 |
| 24 | negbin_glm | 0.794 | 2.000 |
| 24 | poisson_glm | 0.795 | 2.000 |
| 24 | seasonal_naive | 1.016 | 2.000 |

### By volume segment
| segment | model | n | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|---|---|
| 10_50_per_h | seasonal_naive | 332640.000 | 7.415 | 14.254 | 0.253 | 0.016 | 4.749 | 0.003 |
| 10_50_per_h | hist_median_4wk | 332640.000 | 6.009 | 11.640 | 0.205 | -0.537 | 3.152 | 0.000 |
| 10_50_per_h | poisson_glm | 332640.000 | 5.820 | 10.811 | 0.199 | -0.432 | 2.627 | 0.000 |
| 10_50_per_h | negbin_glm | 332640.000 | 5.818 | 10.888 | 0.199 | -0.874 | 2.659 | 0.000 |
| 10_50_per_h | lgb_default | 332640.000 | 5.628 | 9.883 | 0.192 | -0.126 | 2.322 | 0.000 |
| 10_50_per_h | lgb_tuned | 332640.000 | 5.204 | 9.522 | 0.178 | -0.329 | 1.995 | 0.000 |
| 1_10_per_h | seasonal_naive | 116928.000 | 2.413 | 4.116 | 0.516 | 0.044 | 6.718 | 0.082 |
| 1_10_per_h | hist_median_4wk | 116928.000 | 1.952 | 3.156 | 0.418 | -0.090 | 3.028 | 0.033 |
| 1_10_per_h | poisson_glm | 116928.000 | 2.080 | 3.058 | 0.445 | 0.568 | 1.765 | 0.000 |
| 1_10_per_h | negbin_glm | 116928.000 | 2.028 | 3.033 | 0.434 | 0.374 | 1.719 | 0.000 |
| 1_10_per_h | lgb_default | 116928.000 | 1.968 | 3.050 | 0.421 | 0.118 | 2.113 | 0.009 |
| 1_10_per_h | lgb_tuned | 116928.000 | 1.783 | 2.788 | 0.381 | -0.000 | 1.429 | 0.000 |
| over_50_per_h | seasonal_naive | 1088640.000 | 24.771 | 47.979 | 0.176 | 1.201 | 9.680 | 0.000 |
| over_50_per_h | hist_median_4wk | 1088640.000 | 19.966 | 38.677 | 0.142 | 0.203 | 6.166 | 0.000 |
| over_50_per_h | poisson_glm | 1088640.000 | 19.006 | 34.111 | 0.135 | 0.443 | 5.117 | 0.000 |
| over_50_per_h | negbin_glm | 1088640.000 | 19.181 | 34.711 | 0.136 | 1.616 | 5.206 | 0.000 |
| over_50_per_h | lgb_default | 1088640.000 | 16.397 | 29.071 | 0.116 | -0.130 | 3.849 | 0.000 |
| over_50_per_h | lgb_tuned | 1088640.000 | 15.479 | 28.028 | 0.110 | -0.429 | 3.418 | 0.000 |
| under_1_per_h | seasonal_naive | 52416.000 | 0.205 | 0.851 | 1.222 | -0.001 | 2.228 | 0.054 |
| under_1_per_h | hist_median_4wk | 52416.000 | 0.161 | 0.656 | 0.959 | -0.047 | 1.503 | 0.041 |
| under_1_per_h | poisson_glm | 52416.000 | 0.951 | 1.084 | 5.672 | 0.880 | 1.817 | 0.000 |
| under_1_per_h | negbin_glm | 52416.000 | 0.892 | 1.032 | 5.321 | 0.814 | 1.705 | 0.000 |
| under_1_per_h | lgb_default | 52416.000 | 0.548 | 1.047 | 3.271 | 0.376 | 1.500 | 0.015 |
| under_1_per_h | lgb_tuned | 52416.000 | 0.166 | 0.608 | 0.990 | -0.010 | 0.328 | 0.000 |

### Count-model log score (mean negative log predictive likelihood)
| horizon | poisson_glm_logscore | negbin_glm_logscore |
|---|---|---|
| 1 | 4.628 | 3.908 |
| 6 | 5.179 | 4.023 |
| 24 | 5.046 | 3.992 |

### Coherent bottom-up aggregation
| level | horizon | model | mae | wape |
|---|---|---|---|---|
| zone | 1 | seasonal_naive | 18.688 | 0.182 |
| zone | 1 | hist_median_4wk | 15.070 | 0.146 |
| zone | 1 | poisson_glm | 13.645 | 0.133 |
| zone | 1 | negbin_glm | 13.710 | 0.133 |
| zone | 1 | lgb_default | 11.312 | 0.110 |
| zone | 1 | lgb_tuned | 10.561 | 0.103 |
| zone | 6 | seasonal_naive | 18.688 | 0.182 |
| zone | 6 | hist_median_4wk | 15.070 | 0.146 |
| zone | 6 | poisson_glm | 15.017 | 0.146 |
| zone | 6 | negbin_glm | 15.188 | 0.148 |
| zone | 6 | lgb_default | 13.257 | 0.129 |
| zone | 6 | lgb_tuned | 12.467 | 0.121 |
| zone | 24 | seasonal_naive | 18.688 | 0.182 |
| zone | 24 | hist_median_4wk | 15.070 | 0.146 |
| zone | 24 | poisson_glm | 14.566 | 0.142 |
| zone | 24 | negbin_glm | 14.671 | 0.143 |
| zone | 24 | lgb_default | 13.116 | 0.127 |
| zone | 24 | lgb_tuned | 12.428 | 0.121 |
| borough | 1 | seasonal_naive | 465.048 | 0.103 |
| borough | 1 | hist_median_4wk | 389.328 | 0.086 |
| borough | 1 | poisson_glm | 349.949 | 0.078 |
| borough | 1 | negbin_glm | 349.069 | 0.077 |
| borough | 1 | lgb_default | 208.950 | 0.046 |
| borough | 1 | lgb_tuned | 177.004 | 0.039 |
| borough | 6 | seasonal_naive | 465.048 | 0.103 |
| borough | 6 | hist_median_4wk | 389.328 | 0.086 |
| borough | 6 | poisson_glm | 385.907 | 0.086 |
| borough | 6 | negbin_glm | 391.071 | 0.087 |
| borough | 6 | lgb_default | 301.078 | 0.067 |
| borough | 6 | lgb_tuned | 276.186 | 0.061 |
| borough | 24 | seasonal_naive | 465.048 | 0.103 |
| borough | 24 | hist_median_4wk | 389.328 | 0.086 |
| borough | 24 | poisson_glm | 373.028 | 0.083 |
| borough | 24 | negbin_glm | 373.666 | 0.083 |
| borough | 24 | lgb_default | 298.002 | 0.066 |
| borough | 24 | lgb_tuned | 274.784 | 0.061 |
| city | 1 | seasonal_naive | 2304.753 | 0.085 |
| city | 1 | hist_median_4wk | 1993.731 | 0.074 |
| city | 1 | poisson_glm | 1845.060 | 0.068 |
| city | 1 | negbin_glm | 1834.663 | 0.068 |
| city | 1 | lgb_default | 970.865 | 0.036 |
| city | 1 | lgb_tuned | 815.628 | 0.030 |
| city | 6 | seasonal_naive | 2304.753 | 0.085 |
| city | 6 | hist_median_4wk | 1993.731 | 0.074 |
| city | 6 | poisson_glm | 1973.669 | 0.073 |
| city | 6 | negbin_glm | 2003.578 | 0.074 |
| city | 6 | lgb_default | 1476.258 | 0.055 |
| city | 6 | lgb_tuned | 1362.045 | 0.050 |
| city | 24 | seasonal_naive | 2304.753 | 0.085 |
| city | 24 | hist_median_4wk | 1993.731 | 0.074 |
| city | 24 | poisson_glm | 1905.564 | 0.070 |
| city | 24 | negbin_glm | 1902.772 | 0.070 |
| city | 24 | lgb_default | 1456.816 | 0.054 |
| city | 24 | lgb_tuned | 1346.290 | 0.050 |

## Ablation (tuned LightGBM)
| fold | dropped | mae | wape | rounds | mae_change_pct |
|---|---|---|---|---|---|
| ablation_2024-08-01 | none (full model) | 10.907 | 0.112 | 817 | 0.000 |
| ablation_2024-08-01 | recent_lags | 11.129 | 0.115 | 664 | 2.035 |
| ablation_2024-08-01 | rolling_means | 11.276 | 0.116 | 646 | 3.383 |
| ablation_2024-08-01 | seasonal_lags | 11.311 | 0.117 | 998 | 3.709 |
| ablation_2024-08-01 | calendar | 11.866 | 0.122 | 287 | 8.791 |
| ablation_2024-08-01 | zone_identity | 11.584 | 0.119 | 461 | 6.210 |
| ablation_2024-08-01 | city_and_wait_context | 11.089 | 0.114 | 766 | 1.670 |
| ablation_2024-12-01 | none (full model) | 13.925 | 0.128 | 1000 | 0.000 |
| ablation_2024-12-01 | recent_lags | 14.665 | 0.134 | 1000 | 5.311 |
| ablation_2024-12-01 | rolling_means | 14.774 | 0.135 | 1000 | 6.095 |
| ablation_2024-12-01 | seasonal_lags | 14.304 | 0.131 | 996 | 2.718 |
| ablation_2024-12-01 | calendar | 15.908 | 0.146 | 1000 | 14.240 |
| ablation_2024-12-01 | zone_identity | 15.022 | 0.138 | 746 | 7.880 |
| ablation_2024-12-01 | city_and_wait_context | 14.143 | 0.130 | 993 | 1.563 |

## Final test 2025-01-01..2025-12-31 (scored once)
Mean Poisson deviance floors a zero point forecast at 1e-6, so a zero forecast for a positive actual costs about 25 per row; `zero_forecast_positive_share` gives how often each model does this.
### Overall
| model | n | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 6910062.000 | 18.173 | 38.358 | 0.172 | -0.080 | 7.688 | 0.009 |
| hist_median_4wk | 6910062.000 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| poisson_glm | 6910062.000 | 14.684 | 29.291 | 0.139 | 0.076 | 4.447 | 0.000 |
| negbin_glm | 6910062.000 | 14.792 | 29.716 | 0.140 | 0.840 | 4.486 | 0.000 |
| lgb_default | 6910062.000 | 12.899 | 25.173 | 0.122 | 0.481 | 3.529 | 0.001 |
| lgb_tuned | 6910062.000 | 12.177 | 24.433 | 0.115 | 0.171 | 3.079 | 0.000 |
| lgb_tuned_refit | 6910062.000 | 12.073 | 24.177 | 0.114 | 0.023 | 3.032 | 0.000 |
| negbin_glm_refit | 6910062.000 | 14.790 | 29.686 | 0.140 | 0.643 | 4.488 | 0.000 |

### By horizon
| horizon | model | n | mae | rmse | wape | bias | poisson_deviance | zero_forecast_positive_share |
|---|---|---|---|---|---|---|---|---|
| 1 | seasonal_naive | 2303354.000 | 18.173 | 38.359 | 0.172 | -0.081 | 7.688 | 0.009 |
| 1 | hist_median_4wk | 2303354.000 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| 1 | poisson_glm | 2303354.000 | 13.975 | 26.364 | 0.132 | 0.093 | 3.767 | 0.000 |
| 1 | negbin_glm | 2303354.000 | 14.043 | 26.951 | 0.133 | 0.734 | 3.815 | 0.000 |
| 1 | lgb_default | 2303354.000 | 11.616 | 21.548 | 0.110 | 0.426 | 2.772 | 0.002 |
| 1 | lgb_tuned | 2303354.000 | 10.863 | 20.941 | 0.103 | 0.264 | 2.323 | 0.000 |
| 1 | lgb_tuned_refit | 2303354.000 | 10.770 | 20.691 | 0.102 | 0.199 | 2.284 | 0.000 |
| 1 | negbin_glm_refit | 2303354.000 | 14.039 | 26.853 | 0.133 | 0.586 | 3.808 | 0.000 |
| 6 | seasonal_naive | 2303354.000 | 18.173 | 38.358 | 0.172 | -0.080 | 7.688 | 0.009 |
| 6 | hist_median_4wk | 2303354.000 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| 6 | poisson_glm | 2303354.000 | 15.216 | 30.972 | 0.144 | 0.063 | 4.899 | 0.000 |
| 6 | negbin_glm | 2303354.000 | 15.339 | 31.403 | 0.145 | 0.918 | 4.941 | 0.000 |
| 6 | lgb_default | 2303354.000 | 13.550 | 26.614 | 0.128 | 0.516 | 3.856 | 0.001 |
| 6 | lgb_tuned | 2303354.000 | 12.837 | 25.839 | 0.121 | 0.106 | 3.438 | 0.000 |
| 6 | lgb_tuned_refit | 2303354.000 | 12.721 | 25.566 | 0.120 | -0.143 | 3.387 | 0.000 |
| 6 | negbin_glm_refit | 2303354.000 | 15.336 | 31.375 | 0.145 | 0.699 | 4.945 | 0.000 |
| 24 | seasonal_naive | 2303354.000 | 18.173 | 38.357 | 0.172 | -0.080 | 7.688 | 0.009 |
| 24 | hist_median_4wk | 2303354.000 | 15.305 | 32.469 | 0.145 | -0.764 | 5.412 | 0.004 |
| 24 | poisson_glm | 2303354.000 | 14.861 | 30.326 | 0.141 | 0.071 | 4.675 | 0.000 |
| 24 | negbin_glm | 2303354.000 | 14.995 | 30.604 | 0.142 | 0.866 | 4.701 | 0.000 |
| 24 | lgb_default | 2303354.000 | 13.530 | 26.988 | 0.128 | 0.501 | 3.960 | 0.001 |
| 24 | lgb_tuned | 2303354.000 | 12.830 | 26.167 | 0.121 | 0.142 | 3.475 | 0.000 |
| 24 | lgb_tuned_refit | 2303354.000 | 12.728 | 25.920 | 0.120 | 0.013 | 3.426 | 0.000 |
| 24 | negbin_glm_refit | 2303354.000 | 14.994 | 30.631 | 0.142 | 0.645 | 4.711 | 0.000 |

### Comparisons
| horizon | model | reference | ratio | ci_low | ci_high | days |
|---|---|---|---|---|---|---|
| all | hist_median_4wk | seasonal_naive | 0.842 | 0.792 | 0.894 | 365.000 |
| all | poisson_glm | seasonal_naive | 0.808 | 0.772 | 0.845 | 365.000 |
| all | negbin_glm | seasonal_naive | 0.814 | 0.777 | 0.850 | 365.000 |
| all | lgb_default | seasonal_naive | 0.710 | 0.672 | 0.747 | 365.000 |
| all | lgb_tuned | seasonal_naive | 0.670 | 0.630 | 0.709 | 365.000 |
| all | lgb_tuned_refit | seasonal_naive | 0.664 | 0.624 | 0.704 | 365.000 |
| all | negbin_glm_refit | seasonal_naive | 0.814 | 0.778 | 0.850 | 365.000 |
| all | seasonal_naive | hist_median_4wk | 1.187 | 1.119 | 1.263 | 365.000 |
| all | poisson_glm | hist_median_4wk | 0.959 | 0.923 | 0.994 | 365.000 |
| all | negbin_glm | hist_median_4wk | 0.966 | 0.933 | 0.998 | 365.000 |
| all | lgb_default | hist_median_4wk | 0.843 | 0.804 | 0.880 | 365.000 |
| all | lgb_tuned | hist_median_4wk | 0.796 | 0.753 | 0.838 | 365.000 |
| all | lgb_tuned_refit | hist_median_4wk | 0.789 | 0.743 | 0.833 | 365.000 |
| all | negbin_glm_refit | hist_median_4wk | 0.966 | 0.932 | 0.999 | 365.000 |
| all | lgb_tuned | negbin_glm | 0.823 | 0.798 | 0.847 | 365.000 |
| all | lgb_tuned | poisson_glm | 0.829 | 0.804 | 0.852 | 365.000 |
| all | lgb_tuned | lgb_default | 0.944 | 0.932 | 0.955 | 365.000 |
| all | lgb_tuned_refit | lgb_tuned | 0.991 | 0.983 | 0.998 | 365.000 |
| all | negbin_glm_refit | negbin_glm | 1.000 | 0.998 | 1.002 | 365.000 |
| 1 | hist_median_4wk | seasonal_naive | 0.842 | 0.791 | 0.894 | 365.000 |
| 1 | poisson_glm | seasonal_naive | 0.769 | 0.730 | 0.809 | 365.000 |
| 1 | negbin_glm | seasonal_naive | 0.773 | 0.735 | 0.810 | 365.000 |
| 1 | lgb_default | seasonal_naive | 0.639 | 0.602 | 0.677 | 365.000 |
| 1 | lgb_tuned | seasonal_naive | 0.598 | 0.559 | 0.637 | 365.000 |
| 1 | lgb_tuned_refit | seasonal_naive | 0.593 | 0.554 | 0.632 | 365.000 |
| 1 | negbin_glm_refit | seasonal_naive | 0.773 | 0.735 | 0.810 | 365.000 |
| 1 | seasonal_naive | hist_median_4wk | 1.187 | 1.118 | 1.264 | 365.000 |
| 1 | poisson_glm | hist_median_4wk | 0.913 | 0.860 | 0.964 | 365.000 |
| 1 | negbin_glm | hist_median_4wk | 0.918 | 0.870 | 0.962 | 365.000 |
| 1 | lgb_default | hist_median_4wk | 0.759 | 0.714 | 0.804 | 365.000 |
| 1 | lgb_tuned | hist_median_4wk | 0.710 | 0.661 | 0.758 | 365.000 |
| 1 | lgb_tuned_refit | hist_median_4wk | 0.704 | 0.653 | 0.754 | 365.000 |
| 1 | negbin_glm_refit | hist_median_4wk | 0.917 | 0.868 | 0.964 | 365.000 |
| 1 | lgb_tuned | negbin_glm | 0.774 | 0.751 | 0.795 | 365.000 |
| 1 | lgb_tuned | poisson_glm | 0.777 | 0.756 | 0.797 | 365.000 |
| 1 | lgb_tuned | lgb_default | 0.935 | 0.923 | 0.946 | 365.000 |
| 1 | lgb_tuned_refit | lgb_tuned | 0.991 | 0.984 | 0.997 | 365.000 |
| 1 | negbin_glm_refit | negbin_glm | 1.000 | 0.997 | 1.002 | 365.000 |
| 6 | hist_median_4wk | seasonal_naive | 0.842 | 0.791 | 0.894 | 365.000 |
| 6 | poisson_glm | seasonal_naive | 0.837 | 0.800 | 0.875 | 365.000 |
| 6 | negbin_glm | seasonal_naive | 0.844 | 0.804 | 0.883 | 365.000 |
| 6 | lgb_default | seasonal_naive | 0.746 | 0.706 | 0.784 | 365.000 |
| 6 | lgb_tuned | seasonal_naive | 0.706 | 0.663 | 0.748 | 365.000 |
| 6 | lgb_tuned_refit | seasonal_naive | 0.700 | 0.657 | 0.741 | 365.000 |
| 6 | negbin_glm_refit | seasonal_naive | 0.844 | 0.806 | 0.882 | 365.000 |
| 6 | seasonal_naive | hist_median_4wk | 1.187 | 1.118 | 1.264 | 365.000 |
| 6 | poisson_glm | hist_median_4wk | 0.994 | 0.965 | 1.021 | 365.000 |
| 6 | negbin_glm | hist_median_4wk | 1.002 | 0.978 | 1.025 | 365.000 |
| 6 | lgb_default | hist_median_4wk | 0.885 | 0.848 | 0.922 | 365.000 |
| 6 | lgb_tuned | hist_median_4wk | 0.839 | 0.797 | 0.880 | 365.000 |
| 6 | lgb_tuned_refit | hist_median_4wk | 0.831 | 0.785 | 0.875 | 365.000 |
| 6 | negbin_glm_refit | hist_median_4wk | 1.002 | 0.976 | 1.026 | 365.000 |
| 6 | lgb_tuned | negbin_glm | 0.837 | 0.807 | 0.867 | 365.000 |
| 6 | lgb_tuned | poisson_glm | 0.844 | 0.815 | 0.872 | 365.000 |
| 6 | lgb_tuned | lgb_default | 0.947 | 0.935 | 0.959 | 365.000 |
| 6 | lgb_tuned_refit | lgb_tuned | 0.991 | 0.981 | 0.998 | 365.000 |
| 6 | negbin_glm_refit | negbin_glm | 1.000 | 0.998 | 1.002 | 365.000 |
| 24 | hist_median_4wk | seasonal_naive | 0.842 | 0.791 | 0.894 | 365.000 |
| 24 | poisson_glm | seasonal_naive | 0.818 | 0.779 | 0.855 | 365.000 |
| 24 | negbin_glm | seasonal_naive | 0.825 | 0.786 | 0.862 | 365.000 |
| 24 | lgb_default | seasonal_naive | 0.745 | 0.703 | 0.784 | 365.000 |
| 24 | lgb_tuned | seasonal_naive | 0.706 | 0.663 | 0.746 | 365.000 |
| 24 | lgb_tuned_refit | seasonal_naive | 0.700 | 0.658 | 0.740 | 365.000 |
| 24 | negbin_glm_refit | seasonal_naive | 0.825 | 0.786 | 0.861 | 365.000 |
| 24 | seasonal_naive | hist_median_4wk | 1.187 | 1.118 | 1.264 | 365.000 |
| 24 | poisson_glm | hist_median_4wk | 0.971 | 0.939 | 1.001 | 365.000 |
| 24 | negbin_glm | hist_median_4wk | 0.980 | 0.948 | 1.009 | 365.000 |
| 24 | lgb_default | hist_median_4wk | 0.884 | 0.850 | 0.917 | 365.000 |
| 24 | lgb_tuned | hist_median_4wk | 0.838 | 0.798 | 0.878 | 365.000 |
| 24 | lgb_tuned_refit | hist_median_4wk | 0.832 | 0.788 | 0.873 | 365.000 |
| 24 | negbin_glm_refit | hist_median_4wk | 0.980 | 0.947 | 1.010 | 365.000 |
| 24 | lgb_tuned | negbin_glm | 0.856 | 0.831 | 0.879 | 365.000 |
| 24 | lgb_tuned | poisson_glm | 0.863 | 0.838 | 0.887 | 365.000 |
| 24 | lgb_tuned | lgb_default | 0.948 | 0.936 | 0.959 | 365.000 |
| 24 | lgb_tuned_refit | lgb_tuned | 0.992 | 0.983 | 0.999 | 365.000 |
| 24 | negbin_glm_refit | negbin_glm | 1.000 | 0.998 | 1.002 | 365.000 |

### By borough
| borough_name | model | mae | wape |
|---|---|---|---|
| Bronx | seasonal_naive | 12.971 | 0.156 |
| Bronx | hist_median_4wk | 10.793 | 0.129 |
| Bronx | poisson_glm | 10.755 | 0.129 |
| Bronx | negbin_glm | 10.689 | 0.128 |
| Bronx | lgb_default | 9.711 | 0.116 |
| Bronx | lgb_tuned | 9.117 | 0.109 |
| Bronx | lgb_tuned_refit | 9.057 | 0.109 |
| Bronx | negbin_glm_refit | 10.713 | 0.128 |
| Brooklyn | seasonal_naive | 20.708 | 0.169 |
| Brooklyn | hist_median_4wk | 17.220 | 0.141 |
| Brooklyn | poisson_glm | 16.712 | 0.137 |
| Brooklyn | negbin_glm | 16.853 | 0.138 |
| Brooklyn | lgb_default | 14.745 | 0.121 |
| Brooklyn | lgb_tuned | 13.889 | 0.114 |
| Brooklyn | lgb_tuned_refit | 13.762 | 0.113 |
| Brooklyn | negbin_glm_refit | 16.845 | 0.138 |
| EWR | seasonal_naive | 0.003 | 2.001 |
| EWR | hist_median_4wk | 0.002 | 1.071 |
| EWR | poisson_glm | 0.911 | 569.875 |
| EWR | negbin_glm | 0.851 | 532.178 |
| EWR | lgb_default | 1.863 | 1165.359 |
| EWR | lgb_tuned | 0.003 | 1.641 |
| EWR | lgb_tuned_refit | 0.003 | 1.587 |
| EWR | negbin_glm_refit | 0.852 | 533.205 |
| Manhattan | seasonal_naive | 25.963 | 0.174 |
| Manhattan | hist_median_4wk | 22.335 | 0.150 |
| Manhattan | poisson_glm | 20.650 | 0.138 |
| Manhattan | negbin_glm | 20.922 | 0.140 |
| Manhattan | lgb_default | 17.500 | 0.117 |
| Manhattan | lgb_tuned | 16.542 | 0.111 |
| Manhattan | lgb_tuned_refit | 16.391 | 0.110 |
| Manhattan | negbin_glm_refit | 20.905 | 0.140 |
| Queens | seasonal_naive | 15.428 | 0.176 |
| Queens | hist_median_4wk | 12.828 | 0.147 |
| Queens | poisson_glm | 12.607 | 0.144 |
| Queens | negbin_glm | 12.671 | 0.145 |
| Queens | lgb_default | 11.385 | 0.130 |
| Queens | lgb_tuned | 10.838 | 0.124 |
| Queens | lgb_tuned_refit | 10.745 | 0.123 |
| Queens | negbin_glm_refit | 12.666 | 0.145 |
| Staten Island | seasonal_naive | 5.128 | 0.236 |
| Staten Island | hist_median_4wk | 4.221 | 0.194 |
| Staten Island | poisson_glm | 4.220 | 0.194 |
| Staten Island | negbin_glm | 4.198 | 0.193 |
| Staten Island | lgb_default | 4.021 | 0.185 |
| Staten Island | lgb_tuned | 3.702 | 0.170 |
| Staten Island | lgb_tuned_refit | 3.689 | 0.170 |
| Staten Island | negbin_glm_refit | 4.211 | 0.194 |

### By volume segment
| segment | model | mae | wape |
|---|---|---|---|
| 10_50_per_h | seasonal_naive | 7.547 | 0.246 |
| 10_50_per_h | hist_median_4wk | 6.280 | 0.204 |
| 10_50_per_h | poisson_glm | 6.064 | 0.197 |
| 10_50_per_h | negbin_glm | 6.052 | 0.197 |
| 10_50_per_h | lgb_default | 5.845 | 0.190 |
| 10_50_per_h | lgb_tuned | 5.375 | 0.175 |
| 10_50_per_h | lgb_tuned_refit | 5.347 | 0.174 |
| 10_50_per_h | negbin_glm_refit | 6.059 | 0.197 |
| 1_10_per_h | seasonal_naive | 2.461 | 0.508 |
| 1_10_per_h | hist_median_4wk | 2.035 | 0.420 |
| 1_10_per_h | poisson_glm | 2.143 | 0.442 |
| 1_10_per_h | negbin_glm | 2.094 | 0.432 |
| 1_10_per_h | lgb_default | 2.056 | 0.425 |
| 1_10_per_h | lgb_tuned | 1.839 | 0.380 |
| 1_10_per_h | lgb_tuned_refit | 1.835 | 0.379 |
| 1_10_per_h | negbin_glm_refit | 2.094 | 0.432 |
| over_50_per_h | seasonal_naive | 23.876 | 0.166 |
| over_50_per_h | hist_median_4wk | 20.136 | 0.140 |
| over_50_per_h | poisson_glm | 19.249 | 0.134 |
| over_50_per_h | negbin_glm | 19.418 | 0.135 |
| over_50_per_h | lgb_default | 16.747 | 0.116 |
| over_50_per_h | lgb_tuned | 15.882 | 0.110 |
| over_50_per_h | lgb_tuned_refit | 15.739 | 0.109 |
| over_50_per_h | negbin_glm_refit | 19.412 | 0.135 |
| under_1_per_h | seasonal_naive | 0.132 | 1.244 |
| under_1_per_h | hist_median_4wk | 0.106 | 0.994 |
| under_1_per_h | poisson_glm | 0.932 | 8.749 |
| under_1_per_h | negbin_glm | 0.872 | 8.190 |
| under_1_per_h | lgb_default | 0.559 | 5.247 |
| under_1_per_h | lgb_tuned | 0.116 | 1.091 |
| under_1_per_h | lgb_tuned_refit | 0.115 | 1.083 |
| under_1_per_h | negbin_glm_refit | 0.874 | 8.203 |

### Stress periods
| stress | model | mae | wape |
|---|---|---|---|
| congestion_pricing_launch | seasonal_naive | 23.964 | 0.230 |
| congestion_pricing_launch | hist_median_4wk | 18.656 | 0.179 |
| congestion_pricing_launch | poisson_glm | 17.923 | 0.172 |
| congestion_pricing_launch | negbin_glm | 17.812 | 0.171 |
| congestion_pricing_launch | lgb_default | 14.025 | 0.135 |
| congestion_pricing_launch | lgb_tuned | 11.709 | 0.112 |
| congestion_pricing_launch | lgb_tuned_refit | 11.709 | 0.112 |
| congestion_pricing_launch | negbin_glm_refit | 17.812 | 0.171 |
| normal | seasonal_naive | 17.097 | 0.161 |
| normal | hist_median_4wk | 14.219 | 0.134 |
| normal | poisson_glm | 13.994 | 0.132 |
| normal | negbin_glm | 14.060 | 0.133 |
| normal | lgb_default | 12.468 | 0.118 |
| normal | lgb_tuned | 11.879 | 0.112 |
| normal | lgb_tuned_refit | 11.836 | 0.112 |
| normal | negbin_glm_refit | 14.072 | 0.133 |
| thanksgiving_2025 | seasonal_naive | 37.753 | 0.373 |
| thanksgiving_2025 | hist_median_4wk | 36.592 | 0.361 |
| thanksgiving_2025 | poisson_glm | 30.004 | 0.296 |
| thanksgiving_2025 | negbin_glm | 31.220 | 0.308 |
| thanksgiving_2025 | lgb_default | 21.062 | 0.208 |
| thanksgiving_2025 | lgb_tuned | 17.746 | 0.175 |
| thanksgiving_2025 | lgb_tuned_refit | 17.705 | 0.175 |
| thanksgiving_2025 | negbin_glm_refit | 30.914 | 0.305 |
| year_end_holidays_2025 | seasonal_naive | 33.191 | 0.333 |
| year_end_holidays_2025 | hist_median_4wk | 32.735 | 0.328 |
| year_end_holidays_2025 | poisson_glm | 23.730 | 0.238 |
| year_end_holidays_2025 | negbin_glm | 24.805 | 0.249 |
| year_end_holidays_2025 | lgb_default | 20.175 | 0.202 |
| year_end_holidays_2025 | lgb_tuned | 18.677 | 0.187 |
| year_end_holidays_2025 | lgb_tuned_refit | 16.736 | 0.168 |
| year_end_holidays_2025 | negbin_glm_refit | 24.526 | 0.246 |

### By month
| month | model | mae | wape |
|---|---|---|---|
| 2025-01 | seasonal_naive | 21.134 | 0.203 |
| 2025-01 | hist_median_4wk | 20.888 | 0.200 |
| 2025-01 | poisson_glm | 18.690 | 0.179 |
| 2025-01 | negbin_glm | 18.730 | 0.180 |
| 2025-01 | lgb_default | 15.485 | 0.148 |
| 2025-01 | lgb_tuned | 13.460 | 0.129 |
| 2025-01 | lgb_tuned_refit | 13.460 | 0.129 |
| 2025-01 | negbin_glm_refit | 18.730 | 0.180 |
| 2025-02 | seasonal_naive | 16.510 | 0.151 |
| 2025-02 | hist_median_4wk | 13.126 | 0.120 |
| 2025-02 | poisson_glm | 13.167 | 0.120 |
| 2025-02 | negbin_glm | 13.168 | 0.120 |
| 2025-02 | lgb_default | 11.840 | 0.108 |
| 2025-02 | lgb_tuned | 11.504 | 0.105 |
| 2025-02 | lgb_tuned_refit | 11.504 | 0.105 |
| 2025-02 | negbin_glm_refit | 13.168 | 0.120 |
| 2025-03 | seasonal_naive | 14.729 | 0.140 |
| 2025-03 | hist_median_4wk | 12.753 | 0.121 |
| 2025-03 | poisson_glm | 13.178 | 0.125 |
| 2025-03 | negbin_glm | 13.444 | 0.128 |
| 2025-03 | lgb_default | 11.784 | 0.112 |
| 2025-03 | lgb_tuned | 11.273 | 0.107 |
| 2025-03 | lgb_tuned_refit | 11.273 | 0.107 |
| 2025-03 | negbin_glm_refit | 13.444 | 0.128 |
| 2025-04 | seasonal_naive | 15.805 | 0.152 |
| 2025-04 | hist_median_4wk | 12.439 | 0.119 |
| 2025-04 | poisson_glm | 12.414 | 0.119 |
| 2025-04 | negbin_glm | 12.440 | 0.119 |
| 2025-04 | lgb_default | 11.209 | 0.107 |
| 2025-04 | lgb_tuned | 10.647 | 0.102 |
| 2025-04 | lgb_tuned_refit | 10.614 | 0.102 |
| 2025-04 | negbin_glm_refit | 12.444 | 0.119 |
| 2025-05 | seasonal_naive | 17.645 | 0.164 |
| 2025-05 | hist_median_4wk | 14.658 | 0.136 |
| 2025-05 | poisson_glm | 14.141 | 0.131 |
| 2025-05 | negbin_glm | 14.307 | 0.133 |
| 2025-05 | lgb_default | 12.836 | 0.119 |
| 2025-05 | lgb_tuned | 12.257 | 0.114 |
| 2025-05 | lgb_tuned_refit | 12.262 | 0.114 |
| 2025-05 | negbin_glm_refit | 14.307 | 0.133 |
| 2025-06 | seasonal_naive | 17.491 | 0.167 |
| 2025-06 | hist_median_4wk | 13.838 | 0.132 |
| 2025-06 | poisson_glm | 13.842 | 0.132 |
| 2025-06 | negbin_glm | 13.975 | 0.133 |
| 2025-06 | lgb_default | 12.598 | 0.120 |
| 2025-06 | lgb_tuned | 12.225 | 0.117 |
| 2025-06 | lgb_tuned_refit | 12.213 | 0.116 |
| 2025-06 | negbin_glm_refit | 13.973 | 0.133 |
| 2025-07 | seasonal_naive | 18.578 | 0.185 |
| 2025-07 | hist_median_4wk | 14.775 | 0.147 |
| 2025-07 | poisson_glm | 14.257 | 0.142 |
| 2025-07 | negbin_glm | 14.397 | 0.143 |
| 2025-07 | lgb_default | 12.456 | 0.124 |
| 2025-07 | lgb_tuned | 11.700 | 0.116 |
| 2025-07 | lgb_tuned_refit | 11.707 | 0.117 |
| 2025-07 | negbin_glm_refit | 14.399 | 0.143 |
| 2025-08 | seasonal_naive | 14.120 | 0.143 |
| 2025-08 | hist_median_4wk | 11.839 | 0.120 |
| 2025-08 | poisson_glm | 11.977 | 0.122 |
| 2025-08 | negbin_glm | 12.155 | 0.123 |
| 2025-08 | lgb_default | 10.908 | 0.111 |
| 2025-08 | lgb_tuned | 10.528 | 0.107 |
| 2025-08 | lgb_tuned_refit | 10.425 | 0.106 |
| 2025-08 | negbin_glm_refit | 12.073 | 0.123 |
| 2025-09 | seasonal_naive | 17.331 | 0.169 |
| 2025-09 | hist_median_4wk | 15.168 | 0.148 |
| 2025-09 | poisson_glm | 14.561 | 0.142 |
| 2025-09 | negbin_glm | 14.491 | 0.141 |
| 2025-09 | lgb_default | 12.399 | 0.121 |
| 2025-09 | lgb_tuned | 11.459 | 0.112 |
| 2025-09 | lgb_tuned_refit | 11.540 | 0.112 |
| 2025-09 | negbin_glm_refit | 14.519 | 0.141 |
| 2025-10 | seasonal_naive | 15.942 | 0.146 |
| 2025-10 | hist_median_4wk | 13.331 | 0.122 |
| 2025-10 | poisson_glm | 13.401 | 0.123 |
| 2025-10 | negbin_glm | 13.301 | 0.122 |
| 2025-10 | lgb_default | 12.132 | 0.111 |
| 2025-10 | lgb_tuned | 11.758 | 0.108 |
| 2025-10 | lgb_tuned_refit | 11.634 | 0.107 |
| 2025-10 | negbin_glm_refit | 13.368 | 0.123 |
| 2025-11 | seasonal_naive | 20.836 | 0.190 |
| 2025-11 | hist_median_4wk | 17.539 | 0.160 |
| 2025-11 | poisson_glm | 16.859 | 0.154 |
| 2025-11 | negbin_glm | 17.118 | 0.156 |
| 2025-11 | lgb_default | 14.362 | 0.131 |
| 2025-11 | lgb_tuned | 13.448 | 0.123 |
| 2025-11 | lgb_tuned_refit | 13.332 | 0.122 |
| 2025-11 | negbin_glm_refit | 17.084 | 0.156 |
| 2025-12 | seasonal_naive | 27.753 | 0.246 |
| 2025-12 | hist_median_4wk | 23.022 | 0.204 |
| 2025-12 | poisson_glm | 19.541 | 0.173 |
| 2025-12 | negbin_glm | 19.786 | 0.175 |
| 2025-12 | lgb_default | 16.641 | 0.147 |
| 2025-12 | lgb_tuned | 15.768 | 0.140 |
| 2025-12 | lgb_tuned_refit | 14.835 | 0.131 |
| 2025-12 | negbin_glm_refit | 19.775 | 0.175 |

### MASE
| fold | horizon | model | zones_defined | zones_undefined | mase_median | mase_mean |
|---|---|---|---|---|---|---|
| final_static | 1 | seasonal_naive | 261 | 2 | 1.008 | 1.006 |
| final_static | 1 | hist_median_4wk | 261 | 2 | 0.841 | 0.837 |
| final_static | 1 | poisson_glm | 261 | 2 | 0.806 | 2.366 |
| final_static | 1 | negbin_glm | 261 | 2 | 0.802 | 2.269 |
| final_static | 1 | lgb_default | 261 | 2 | 0.703 | 2.461 |
| final_static | 1 | lgb_tuned | 261 | 2 | 0.648 | 0.648 |
| final_static | 1 | lgb_tuned_refit | 261 | 2 | 0.642 | 0.643 |
| final_static | 1 | negbin_glm_refit | 261 | 2 | 0.802 | 2.271 |
| final_static | 6 | seasonal_naive | 261 | 2 | 1.008 | 1.006 |
| final_static | 6 | hist_median_4wk | 261 | 2 | 0.841 | 0.837 |
| final_static | 6 | poisson_glm | 261 | 2 | 0.843 | 2.386 |
| final_static | 6 | negbin_glm | 261 | 2 | 0.843 | 2.278 |
| final_static | 6 | lgb_default | 261 | 2 | 0.784 | 2.943 |
| final_static | 6 | lgb_tuned | 261 | 2 | 0.733 | 0.730 |
| final_static | 6 | lgb_tuned_refit | 261 | 2 | 0.729 | 0.725 |
| final_static | 6 | negbin_glm_refit | 261 | 2 | 0.844 | 2.282 |
| final_static | 24 | seasonal_naive | 261 | 2 | 1.008 | 1.006 |
| final_static | 24 | hist_median_4wk | 261 | 2 | 0.841 | 0.837 |
| final_static | 24 | poisson_glm | 261 | 2 | 0.824 | 2.389 |
| final_static | 24 | negbin_glm | 261 | 2 | 0.825 | 2.279 |
| final_static | 24 | lgb_default | 261 | 2 | 0.774 | 2.938 |
| final_static | 24 | lgb_tuned | 261 | 2 | 0.729 | 0.727 |
| final_static | 24 | lgb_tuned_refit | 261 | 2 | 0.725 | 0.722 |
| final_static | 24 | negbin_glm_refit | 261 | 2 | 0.827 | 2.283 |

### Coherent bottom-up aggregation
| level | horizon | model | mae | wape |
|---|---|---|---|---|
| zone | 1 | seasonal_naive | 18.173 | 0.172 |
| zone | 1 | hist_median_4wk | 15.305 | 0.145 |
| zone | 1 | poisson_glm | 13.975 | 0.132 |
| zone | 1 | negbin_glm | 14.043 | 0.133 |
| zone | 1 | lgb_default | 11.616 | 0.110 |
| zone | 1 | lgb_tuned | 10.863 | 0.103 |
| zone | 1 | lgb_tuned_refit | 10.770 | 0.102 |
| zone | 1 | negbin_glm_refit | 14.039 | 0.133 |
| zone | 6 | seasonal_naive | 18.173 | 0.172 |
| zone | 6 | hist_median_4wk | 15.305 | 0.145 |
| zone | 6 | poisson_glm | 15.216 | 0.144 |
| zone | 6 | negbin_glm | 15.339 | 0.145 |
| zone | 6 | lgb_default | 13.550 | 0.128 |
| zone | 6 | lgb_tuned | 12.837 | 0.121 |
| zone | 6 | lgb_tuned_refit | 12.721 | 0.120 |
| zone | 6 | negbin_glm_refit | 15.336 | 0.145 |
| zone | 24 | seasonal_naive | 18.173 | 0.172 |
| zone | 24 | hist_median_4wk | 15.305 | 0.145 |
| zone | 24 | poisson_glm | 14.861 | 0.141 |
| zone | 24 | negbin_glm | 14.995 | 0.142 |
| zone | 24 | lgb_default | 13.530 | 0.128 |
| zone | 24 | lgb_tuned | 12.830 | 0.121 |
| zone | 24 | lgb_tuned_refit | 12.728 | 0.120 |
| zone | 24 | negbin_glm_refit | 14.994 | 0.142 |
| borough | 1 | seasonal_naive | 444.894 | 0.096 |
| borough | 1 | hist_median_4wk | 391.713 | 0.085 |
| borough | 1 | poisson_glm | 364.673 | 0.079 |
| borough | 1 | negbin_glm | 362.353 | 0.078 |
| borough | 1 | lgb_default | 224.110 | 0.048 |
| borough | 1 | lgb_tuned | 188.434 | 0.041 |
| borough | 1 | lgb_tuned_refit | 185.680 | 0.040 |
| borough | 1 | negbin_glm_refit | 362.315 | 0.078 |
| borough | 6 | seasonal_naive | 444.891 | 0.096 |
| borough | 6 | hist_median_4wk | 391.713 | 0.085 |
| borough | 6 | poisson_glm | 392.265 | 0.085 |
| borough | 6 | negbin_glm | 392.300 | 0.085 |
| borough | 6 | lgb_default | 315.141 | 0.068 |
| borough | 6 | lgb_tuned | 291.610 | 0.063 |
| borough | 6 | lgb_tuned_refit | 286.589 | 0.062 |
| borough | 6 | negbin_glm_refit | 391.627 | 0.085 |
| borough | 24 | seasonal_naive | 444.886 | 0.096 |
| borough | 24 | hist_median_4wk | 391.713 | 0.085 |
| borough | 24 | poisson_glm | 382.441 | 0.083 |
| borough | 24 | negbin_glm | 384.726 | 0.083 |
| borough | 24 | lgb_default | 313.383 | 0.068 |
| borough | 24 | lgb_tuned | 288.912 | 0.062 |
| borough | 24 | lgb_tuned_refit | 285.018 | 0.062 |
| borough | 24 | negbin_glm_refit | 384.298 | 0.083 |
| city | 1 | seasonal_naive | 2221.298 | 0.080 |
| city | 1 | hist_median_4wk | 1994.569 | 0.072 |
| city | 1 | poisson_glm | 1926.949 | 0.069 |
| city | 1 | negbin_glm | 1907.855 | 0.069 |
| city | 1 | lgb_default | 1085.773 | 0.039 |
| city | 1 | lgb_tuned | 884.659 | 0.032 |
| city | 1 | lgb_tuned_refit | 875.957 | 0.032 |
| city | 1 | negbin_glm_refit | 1909.087 | 0.069 |
| city | 6 | seasonal_naive | 2221.284 | 0.080 |
| city | 6 | hist_median_4wk | 1994.569 | 0.072 |
| city | 6 | poisson_glm | 1992.918 | 0.072 |
| city | 6 | negbin_glm | 1985.519 | 0.071 |
| city | 6 | lgb_default | 1578.717 | 0.057 |
| city | 6 | lgb_tuned | 1464.632 | 0.053 |
| city | 6 | lgb_tuned_refit | 1438.179 | 0.052 |
| city | 6 | negbin_glm_refit | 1983.580 | 0.071 |
| city | 24 | seasonal_naive | 2221.216 | 0.080 |
| city | 24 | hist_median_4wk | 1994.569 | 0.072 |
| city | 24 | poisson_glm | 1937.434 | 0.070 |
| city | 24 | negbin_glm | 1944.964 | 0.070 |
| city | 24 | lgb_default | 1549.965 | 0.056 |
| city | 24 | lgb_tuned | 1416.478 | 0.051 |
| city | 24 | lgb_tuned_refit | 1405.084 | 0.051 |
| city | 24 | negbin_glm_refit | 1941.875 | 0.070 |

### Count-model log score
| horizon | poisson_glm_logscore | negbin_glm_logscore |
|---|---|---|
| 1 | 4.732 | 3.954 |
| 6 | 5.298 | 4.065 |
| 24 | 5.186 | 4.041 |

### Feature attribution (TreeSHAP and gain)
SHAP values are in the booster's raw-score units: log scale for Poisson/Tweedie objectives.
| feature | mean_abs_shap | gain | gain_share |
|---|---|---|---|
| y_same_hour_4wk_mean | 0.963 | 339047691.868 | 0.865 |
| y_roll168 | 0.342 | 2245942.357 | 0.006 |
| target_hour | 0.152 | 1083993.235 | 0.003 |
| y_roll24 | 0.146 | 813753.447 | 0.002 |
| zone | 0.099 | 2447934.602 | 0.006 |
| y_origin | 0.085 | 1517546.185 | 0.004 |
| y_same_hour_last_week | 0.057 | 42872202.849 | 0.109 |
| target_dow | 0.055 | 593182.394 | 0.002 |
| horizon | 0.025 | 401924.713 | 0.001 |
| city_origin | 0.022 | 484964.108 | 0.001 |
| y_origin_lag1 | 0.021 | 121049.891 | 0.000 |
| borough | 0.007 | 30926.692 | 0.000 |
| wait_p50_origin | 0.005 | 97038.820 | 0.000 |
| target_holiday | 0.005 | 349864.837 | 0.001 |
| missing_share24 | 0.000 | 3224.664 | 0.000 |

## Compute
| stage | model | fit_s_mean | fit_s_max |
|---|---|---|---|
| cv | lgb_default | 50.700 | 53.300 |
| cv | lgb_tuned | 125.600 | 138.100 |
| cv | negbin_glm | 47.400 | 48.400 |
| cv | poisson_glm | 21.900 | 23.200 |
| final | lgb_default | 40.700 | 40.700 |
| final | lgb_tuned | 84.100 | 99.600 |
| final | negbin_glm | 41.400 | 42.000 |
| final | poisson_glm | 20.900 | 20.900 |

Stage wall-clock seconds: {'eda': 4.5, 'tune': 3028.1, 'cv': 822.3, 'ablation': 1284.2, 'final': 1279.7, 'compare': 62.9, 'persistence': 6.2}
