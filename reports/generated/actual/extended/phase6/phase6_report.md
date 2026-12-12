# Phase 6: model observability and data quality (historical replay)

> Monitoring replay of public TLC data for 2024-2025, not a live feed. Protocol:
> docs/adr/0018-phase6-observability-and-data-quality.md. Thresholds come from 2024 variability
> with a budget of one false alert per 26 weeks per family; 2025 shows how they behave.

## Thresholds and alert rates
Primary feature-drift statistic (pre-registered rule): **psi**.

| family | threshold | calibration_windows | calibration_alert_rate | evaluation_alert_rate |
|---|---|---|---|---|
| feature_drift (psi) | 2.521 | 43 | 0.04651 | 0.03922 |
| feature_drift (js) | 2.414 | 43 | 0.04651 | 0.05882 |
| feature_drift (wasserstein) | 3.638 | 43 | 0.06977 | 0.05882 |
| feature_drift (ks) | 3.902 | 43 | 0.06977 | 0.05882 |
| prediction_drift (psi) | 1.879 | 40 | 0.05 | 0.01961 |
| prediction_drift (js) | 1.877 | 40 | 0.05 | 0.01961 |
| prediction_drift (wasserstein) | 1.63 | 40 | 0.05 | 0.01961 |
| prediction_drift (ks) | 1.927 | 40 | 0.025 | 0.01961 |
| feature_missingness | 3.917 | 43 | 0.09302 | 0.07843 |
| completeness | 0 | 43 | 0 | 0 |
| validity (monthly) | 38.58 | 24 | 0.2917 | 0.1667 |

Concept drift (two-sided CUSUM, k = 0.5):

| series | h | estimated_arl_days | alarms_calibration | alarms_evaluation | changepoint_p_calibration | changepoint_p_evaluation |
|---|---|---|---|---|---|---|
| log_skill | 9 | 185.2 | 3 | 3 | 0.254 | 0.178 |
| bias | 6.5 | 206.2 | 2 | 2 | 0.105 | 0.096 |

Interval coverage (regime): band 0.735 to
0.852; calibration alert rate 5.7%,
evaluation 2.0%.

Slices: 37 slices, BH q = 0.1; flag rate
0.0% (2024) and 0.5% (2025);
weeks of silent degradation in 2025: 2.

## Method comparison (injected problems, matched false-alert budget)
| injection | method | detection_rate | baseline_alert_rate | detection_delay_days | detected_within_28_days |
|---|---|---|---|---|---|
| unit_x1.1 | psi | 0.1628 | 0.04651 | nan | nan |
| unit_x1.1 | js | 0.2326 | 0.06977 | nan | nan |
| unit_x1.1 | wasserstein | 0.09302 | 0.06977 | nan | nan |
| unit_x1.1 | ks | 0.06977 | 0.06977 | nan | nan |
| unit_x1.1 | missingness | 0.09302 | 0.09302 | nan | nan |
| unit_x1.25 | psi | 1 | 0.04651 | nan | nan |
| unit_x1.25 | js | 1 | 0.06977 | nan | nan |
| unit_x1.25 | wasserstein | 0.2791 | 0.06977 | nan | nan |
| unit_x1.25 | ks | 0.06977 | 0.06977 | nan | nan |
| unit_x1.25 | missingness | 0.09302 | 0.09302 | nan | nan |
| unit_x1.5 | psi | 1 | 0.04651 | nan | nan |
| unit_x1.5 | js | 1 | 0.06977 | nan | nan |
| unit_x1.5 | wasserstein | 1 | 0.06977 | nan | nan |
| unit_x1.5 | ks | 0.2326 | 0.06977 | nan | nan |
| unit_x1.5 | missingness | 0.09302 | 0.09302 | nan | nan |
| missing_5pct | psi | 0.04651 | 0.04651 | nan | nan |
| missing_5pct | js | 0.06977 | 0.06977 | nan | nan |
| missing_5pct | wasserstein | 0.06977 | 0.06977 | nan | nan |
| missing_5pct | ks | 0.06977 | 0.06977 | nan | nan |
| missing_5pct | missingness | 1 | 0.09302 | nan | nan |
| zone_outage_10pct | psi | 1 | 0.04651 | nan | nan |
| zone_outage_10pct | js | 1 | 0.06977 | nan | nan |
| zone_outage_10pct | wasserstein | 0.06977 | 0.06977 | nan | nan |
| zone_outage_10pct | ks | 0.06977 | 0.06977 | nan | nan |
| zone_outage_10pct | missingness | 0.09302 | 0.09302 | nan | nan |
| stale_wait | psi | 1 | 0.04651 | nan | nan |
| stale_wait | js | 1 | 0.06977 | nan | nan |
| stale_wait | wasserstein | 0.7907 | 0.06977 | nan | nan |
| stale_wait | ks | 0.9535 | 0.06977 | nan | nan |
| stale_wait | missingness | 0.09302 | 0.09302 | nan | nan |
| regression_x1.15 | prediction_psi | nan | nan | 0 | True |
| regression_x1.15 | prediction_js | nan | nan | 0 | True |
| regression_x1.15 | prediction_wasserstein | nan | nan | 0 | True |
| regression_x1.15 | prediction_ks | nan | nan | 0 | True |
| regression_x1.15 | cusum_log_skill | nan | nan | 3 | True |
| regression_x1.15 | cusum_bias | nan | nan | 1 | True |

## Data quality
Schema contract passes for every month: **True**. Training-serving skew:
**0** mismatching feature values.

## Retraining recommendations (2025 backtest)
| policy | vs | ratio | ci_low | ci_high |
|---|---|---|---|---|
| triggered | never | 0.9963 | 0.9872 | 1.003 |
| monthly | never | 0.9922 | 0.9853 | 0.9977 |
| triggered | monthly | 1.004 | 0.9999 | 1.008 |

Refits: {'triggered': 1, 'monthly': 11, 'never': 0}. Backtest uses the skill-ratio CUSUM part of the rule; interval coverage is not available for the static model.

## Champion-challenger and rollback
Challenger: lgb_flow. Fitted without the Phase 2 external columns (the 2025 replay uses the Phase 1 frame only).

| label | promoted_at | rolled_back_at | rollback_delay_days |
|---|---|---|---|
| replay | 2025-02-03 | None | nan |
| drill | 2025-02-03 | 2025-03-03 | 28 |
| drill_control | 2025-02-03 | None | nan |

## Quality gates (end of the 2025 replay)
| kind | gate | pass | evidence |
|---|---|---|---|
| data | schema_compatible | True | required columns present with compatible types |
| data | training_serving_skew_zero | True | 0 mismatching values |
| data | completeness_last_week | True | statistic 0.00 vs 0.00 |
| data | validity_last_month | False | statistic 64.17 vs 38.58 |
| model | coverage_last_4_weeks | False | coverage 0.775, 0.782, 0.778, 0.709 |
| model | challenger_beats_champion | True | ratio 0.991, familywise upper 0.996 |
| model | challenger_no_worse_slice | True | none |

## Limits
- 43 calibration weeks make a 1-in-26 threshold an extrapolation (GEV fit by L-moments); the 2025 alert
  rates are the check, and 2025 is not guaranteed to be free of real change.
- Thresholds flag departures from 2024 behaviour, not from a true in-control state.
- Coverage is monitored for a residual interval method; the static champion in the backtest
  has no intervals, so its retraining rule uses the skill CUSUM only.
