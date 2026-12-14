# Phase 9: out-of-time validation on 2026

*Pre-registered in [ADR-0021](../../../../../docs/adr/0021-phase9-out-of-time-validation.md). 2026-01-01 to 2026-10-31 was scored once with the frozen model. Every number below is read from the files beside this report. Policy results are SIMULATED.*

## Frozen configuration

- Recipe `lgb_flow` (Phase 1 winner `lgb_flow`), external groups none, cadence `monthly`, interval method `regime`.
- Static model trained through 2026-01-01 (exclusive), SHA-256 `b6802076a71200a5`, commit `662f3e9`; 10 decision files hashed.
- 2025 reference: 2025-01-01 to 2025-10-31, same recipe trained a year earlier.

## Confirmatory questions (Holm, family-wise 5%)

| question | estimate [95% CI] | p | Holm p | reading |
|---|---|---|---|---|
| Q1 skill vs 2025 (ratio of MAE/seasonal-naive) | 0.993 [0.919, 1.071] | 0.8389 | 0.8389 | no detectable change in skill against 2025 |
| Q2 adaptive / frozen MAE | 1.004 [1.000, 1.008] | 0.07661 | 0.2298 | no detectable difference |
| Q3 coverage of the 80% interval | 79.4% [77.9%, 80.7%] | 0.4154 | 0.8309 | coverage consistent with 80% |
| Q4 paired simulated cost, lgb_point_mp - static_historical | -200284.575 [-211116.592, -189719.103] | 0.001953 | 0.007812 | still lower simulated cost than the no-forecast policy |


Q4's p-value is corrected (ADR-0021 amendment 3). As first run it was 0.0001 (Holm 0.0004), below 0.001953, the smallest value a sign-flip test on 10 clusters can give. The difference and its interval did not change.

## Accuracy, 2026 against the 2025 reference

| model | mae 2025 | mae 2026 | wape 2025 | wape 2026 |
|---|---|---|---|---|
| hist_median_4wk | 14.3 | 16.2 | 0.1367 | 0.1467 |
| seasonal_naive | 16.93 | 19.17 | 0.1619 | 0.1736 |
| winner_monthly | 11.6 | 13.11 | 0.1109 | 0.1187 |
| winner_quarterly | 11.6 | 13.1 | 0.1109 | 0.1186 |
| winner_static | 11.61 | 13.06 | 0.1111 | 0.1182 |
| winner_triggered | 11.61 | 13.06 | 0.1111 | 0.1182 |


### Where the frozen model's error changed (WAPE by slice)

| dim | slice | 2025 | 2026 | wape_ratio_2026_vs_2025 |
|---|---|---|---|---|
| borough_name | Bronx | 0.1058 | 0.1095 | 1.035 |
| borough_name | Brooklyn | 0.1096 | 0.1173 | 1.071 |
| borough_name | EWR | 1.396 | 1.108 | 0.7931 |
| borough_name | Manhattan | 0.1062 | 0.1148 | 1.081 |
| borough_name | Queens | 0.1201 | 0.1262 | 1.051 |
| borough_name | Staten Island | 0.1684 | 0.1694 | 1.006 |
| congestion_zone | inside | 0.1074 | 0.1174 | 1.093 |
| congestion_zone | outside | 0.1123 | 0.1185 | 1.055 |
| horizon | 1 | 0.1004 | 0.1042 | 1.037 |
| horizon | 24 | 0.1164 | 0.1262 | 1.084 |
| horizon | 6 | 0.1164 | 0.1243 | 1.068 |
| hour | 0 | 0.1473 | 0.154 | 1.045 |
| hour | 1 | 0.1698 | 0.175 | 1.031 |
| hour | 10 | 0.09773 | 0.107 | 1.094 |
| hour | 11 | 0.09807 | 0.1081 | 1.103 |
| hour | 12 | 0.09886 | 0.1086 | 1.099 |
| hour | 13 | 0.09632 | 0.1061 | 1.101 |
| hour | 14 | 0.09742 | 0.106 | 1.088 |
| hour | 15 | 0.09665 | 0.1042 | 1.078 |
| hour | 16 | 0.0979 | 0.1056 | 1.078 |
| hour | 17 | 0.0988 | 0.1064 | 1.077 |
| hour | 18 | 0.1015 | 0.1093 | 1.077 |
| hour | 19 | 0.1054 | 0.112 | 1.063 |
| hour | 2 | 0.1832 | 0.1892 | 1.033 |
| hour | 20 | 0.1079 | 0.1174 | 1.089 |
| hour | 21 | 0.1144 | 0.1187 | 1.037 |
| hour | 22 | 0.1253 | 0.128 | 1.022 |
| hour | 23 | 0.1312 | 0.1328 | 1.013 |
| hour | 3 | 0.1872 | 0.1902 | 1.016 |
| hour | 4 | 0.16 | 0.1642 | 1.027 |
| hour | 5 | 0.1316 | 0.1377 | 1.046 |
| hour | 6 | 0.106 | 0.1132 | 1.067 |
| hour | 7 | 0.1026 | 0.1106 | 1.079 |
| hour | 8 | 0.09793 | 0.1041 | 1.063 |
| hour | 9 | 0.09529 | 0.1034 | 1.085 |
| month | 1 | 0.1276 | 0.1554 | 1.218 |
| month | 10 | 0.1077 | 0.1025 | 0.9518 |
| month | 2 | 0.1047 | 0.14 | 1.337 |
| month | 3 | 0.1068 | 0.1103 | 1.032 |
| month | 4 | 0.1017 | 0.1058 | 1.04 |
| month | 5 | 0.1129 | 0.1093 | 0.9679 |
| month | 6 | 0.1161 | 0.1169 | 1.007 |
| month | 7 | 0.1156 | 0.1196 | 1.034 |
| month | 8 | 0.1058 | 0.1098 | 1.038 |
| month | 9 | 0.1111 | 0.1158 | 1.042 |
| segment | 10_50_per_h | 0.1736 | 0.1758 | 1.013 |
| segment | 1_10_per_h | 0.379 | 0.3646 | 0.9619 |
| segment | over_50_per_h | 0.106 | 0.1136 | 1.072 |
| segment | under_1_per_h | 1.098 | 0.9426 | 0.8587 |


## Model age: static / adaptive MAE by month

| year | slice | winner_monthly | winner_static | static_over_adaptive |
|---|---|---|---|---|
| 2025 | 1 | 13.3 | 13.3 | 1 |
| 2025 | 10 | 11.58 | 11.72 | 1.012 |
| 2025 | 2 | 11.48 | 11.45 | 0.9978 |
| 2025 | 3 | 11.27 | 11.23 | 0.9966 |
| 2025 | 4 | 10.58 | 10.61 | 1.003 |
| 2025 | 5 | 12.22 | 12.17 | 0.9958 |
| 2025 | 6 | 12.11 | 12.18 | 1.006 |
| 2025 | 7 | 11.66 | 11.61 | 0.9959 |
| 2025 | 8 | 10.33 | 10.42 | 1.009 |
| 2025 | 9 | 11.4 | 11.4 | 1 |
| 2026 | 1 | 16.63 | 16.63 | 1 |
| 2026 | 10 | 11.78 | 11.89 | 1.01 |
| 2026 | 2 | 16.03 | 15.74 | 0.9821 |
| 2026 | 3 | 12.34 | 12.45 | 1.009 |
| 2026 | 4 | 11.83 | 11.73 | 0.9922 |
| 2026 | 5 | 12.36 | 12.36 | 0.9997 |
| 2026 | 6 | 12.85 | 12.82 | 0.9982 |
| 2026 | 7 | 12.95 | 12.79 | 0.987 |
| 2026 | 8 | 11.57 | 11.5 | 0.9945 |
| 2026 | 9 | 12.95 | 12.83 | 0.9911 |


## Retraining cadences against static (exploratory)

| year | cadence | ratio | ci_low | ci_high |
|---|---|---|---|---|
| 2025 | quarterly | 0.999 | 0.9968 | 1.001 |
| 2025 | monthly | 0.9984 | 0.9962 | 1.001 |
| 2025 | triggered | 1 | 1 | 1 |
| 2026 | quarterly | 1.003 | 1.001 | 1.006 |
| 2026 | monthly | 1.004 | 0.9994 | 1.008 |
| 2026 | triggered | 1 | 1 | 1 |


## Intervals: frozen against adaptive calibration

| calibration | dim | slice | cov_50 | cov_80 | cov_95 | width_80 | wis |
|---|---|---|---|---|---|---|---|
| adaptive | all | 0 | 0.4958 | 0.7942 | 0.9439 | 39.43 | 7.621 |
| adaptive | month | 1 | 0.4387 | 0.7239 | 0.8987 | 37.79 | 10.15 |
| adaptive | month | 2 | 0.4656 | 0.7517 | 0.908 | 41.05 | 9.769 |
| adaptive | month | 3 | 0.5025 | 0.8065 | 0.9538 | 40.07 | 7.005 |
| adaptive | month | 4 | 0.5131 | 0.8162 | 0.9588 | 39.2 | 6.704 |
| adaptive | month | 5 | 0.5091 | 0.811 | 0.9557 | 40.41 | 7.032 |
| adaptive | month | 6 | 0.498 | 0.7986 | 0.946 | 39.9 | 7.432 |
| adaptive | month | 7 | 0.4897 | 0.7915 | 0.9475 | 38.7 | 7.421 |
| adaptive | month | 8 | 0.5076 | 0.8095 | 0.9547 | 36.87 | 6.625 |
| adaptive | month | 9 | 0.497 | 0.7972 | 0.9481 | 39.45 | 7.489 |
| adaptive | month | 10 | 0.5344 | 0.8331 | 0.9646 | 41.01 | 6.748 |
| frozen | all | 0 | 0.49 | 0.7873 | 0.939 | 38.15 | 7.628 |
| frozen | month | 1 | 0.4387 | 0.7239 | 0.8987 | 37.79 | 10.15 |
| frozen | month | 2 | 0.4594 | 0.7428 | 0.8963 | 39.28 | 9.916 |
| frozen | month | 3 | 0.4942 | 0.7955 | 0.9477 | 38.17 | 6.993 |
| frozen | month | 4 | 0.5051 | 0.8069 | 0.9535 | 37.58 | 6.695 |
| frozen | month | 5 | 0.5031 | 0.8043 | 0.9516 | 39 | 7.019 |
| frozen | month | 6 | 0.4924 | 0.7925 | 0.9421 | 38.63 | 7.423 |
| frozen | month | 7 | 0.4847 | 0.7854 | 0.943 | 37.52 | 7.424 |
| frozen | month | 8 | 0.5004 | 0.8017 | 0.9501 | 35.58 | 6.619 |
| frozen | month | 9 | 0.4903 | 0.7888 | 0.9424 | 38.02 | 7.486 |
| frozen | month | 10 | 0.5289 | 0.8277 | 0.9615 | 40.01 | 6.731 |


## Temporal shift

Feature PSI by month against the frozen model's training window:

| month | city_origin | wait_p50_origin | y_origin | y_roll168 | y_roll24 |
|---|---|---|---|---|---|
| 2026-01 | 0.06182 | 0.05105 | 0.001002 | 0.003811 | 0.003237 |
| 2026-02 | 0.1591 | 0.2501 | 0.007522 | 0.01934 | 0.01435 |
| 2026-03 | 0.09388 | 0.1304 | 0.007442 | 0.02718 | 0.01744 |
| 2026-04 | 0.03266 | 0.00302 | 0.002576 | 0.01786 | 0.006339 |
| 2026-05 | 0.095 | 0.1617 | 0.005481 | 0.01802 | 0.01069 |
| 2026-06 | 0.03857 | 0.3071 | 0.004324 | 0.01885 | 0.007711 |
| 2026-07 | 0.02554 | 0.143 | 0.001573 | 0.007933 | 0.004923 |
| 2026-08 | 0.01521 | 0.1048 | 0.00279 | 0.004524 | 0.00577 |
| 2026-09 | 0.0523 | 0.1861 | 0.002266 | 0.008657 | 0.004493 |
| 2026-10 | 0.1134 | 0.1615 | 0.006939 | 0.0291 | 0.01214 |


Zone-hour demand, each 2026 month against the same month of 2025:

| month | mean_2026 | mean_2025 | total_change_pct | wasserstein | ks | ks_p |
|---|---|---|---|---|---|---|
| 1 | 107 | 104.3 | 2.619 | 2.731 | 0.01421 | 1.39e-17 |
| 2 | 112.5 | 109.4 | 2.771 | 3.126 | 0.02182 | 5.674e-37 |
| 3 | 112.9 | 105.1 | 7.407 | 7.931 | 0.03802 | 3.91e-123 |
| 4 | 110.9 | 104.3 | 6.287 | 6.558 | 0.03095 | 3.297e-79 |
| 5 | 113.1 | 107.8 | 4.904 | 5.31 | 0.02531 | 7.224e-55 |
| 6 | 109.7 | 104.9 | 4.568 | 4.84 | 0.02534 | 3.079e-53 |
| 7 | 106.9 | 100.4 | 6.452 | 6.488 | 0.02669 | 5.45e-61 |
| 8 | 104.7 | 98.48 | 6.34 | 6.244 | 0.02761 | 3.087e-65 |
| 9 | 110.8 | 102.6 | 7.99 | 8.204 | 0.03828 | 5.406e-121 |
| 10 | 116.1 | 108.9 | 6.58 | 7.166 | 0.03411 | 2.536e-99 |


Spearman correlation of the monthly MAE ratio (2026/2025) with mean PSI: -0.20 over 10 months (descriptive only).

### Phase 6 monitor replayed on 2026 (2024 calibration)

Thresholds recomputed from the 2024 calibration windows are identical to the frozen ones: **True**. Alert budget: 0.038 per family-week.

| family | 2026 alert rate | 2025 alert rate |
|---|---|---|
| concept_drift | 0.119 | 0.07843 |
| coverage | 0.07143 | 0.01961 |
| feature_drift | 0.04762 | 0.03922 |
| feature_missingness | 0.04762 | 0.07843 |
| prediction_drift | 0 | 0.01961 |
| completeness | nan | 0 |


## Allocation policies on 2026 demand (SIMULATED)

Adopted Phase 5 policy: `lgb_point_mp`. Windows: winter_2026, late_winter_2026, spring_2026, summer_2026, fall_2026; OD from 2025-10, 2025-11, 2025-12.

| year | policy | reference | diff | ci_low | ci_high | p | days |
|---|---|---|---|---|---|---|---|
| 2026 | seasonal_naive | static_historical | -9.804e+04 | -1.243e+05 | -6.807e+04 | 0.003906 | 70 |
| 2026 | seasonal_naive | lgb_point | 6.237e+04 | 4.06e+04 | 9.109e+04 | 0.001953 | 70 |
| 2026 | median_4wk | static_historical | -1.264e+05 | -1.466e+05 | -1.068e+05 | 0.001953 | 70 |
| 2026 | median_4wk | lgb_point | 3.405e+04 | 1.959e+04 | 5.004e+04 | 0.001953 | 70 |
| 2026 | lgb_point | static_historical | -1.604e+05 | -1.702e+05 | -1.517e+05 | 0.001953 | 70 |
| 2026 | lgb_point_mp | static_historical | -2.003e+05 | -2.111e+05 | -1.897e+05 | 0.001953 | 70 |
| 2026 | lgb_point_mp | lgb_point | -3.987e+04 | -4.3e+04 | -3.69e+04 | 0.001953 | 70 |
| 2026 | oracle_hindsight | static_historical | -2.604e+05 | -2.7e+05 | -2.513e+05 | 0.001953 | 70 |
| 2026 | oracle_hindsight | lgb_point | -9.995e+04 | -1.051e+05 | -9.497e+04 | 0.001953 | 70 |
| 2025 | seasonal_naive | static_historical | -7.804e+04 | -1.06e+05 | -4.636e+04 | 0.001709 | 86 |
| 2025 | seasonal_naive | lgb_point | 8.387e+04 | 5.227e+04 | 1.213e+05 | 0.0002441 | 86 |
| 2025 | median_4wk | static_historical | -1.078e+05 | -1.317e+05 | -7.622e+04 | 0.0007324 | 86 |
| 2025 | median_4wk | lgb_point | 5.413e+04 | 2.501e+04 | 9.392e+04 | 0.0002441 | 86 |
| 2025 | lgb_point | static_historical | -1.619e+05 | -1.728e+05 | -1.527e+05 | 0.0002441 | 86 |
| 2025 | lgb_point_mp | static_historical | -1.989e+05 | -2.14e+05 | -1.869e+05 | 0.0002441 | 86 |
| 2025 | lgb_point_mp | lgb_point | -3.703e+04 | -4.305e+04 | -3.267e+04 | 0.0002441 | 86 |
| 2025 | oracle_hindsight | static_historical | -2.632e+05 | -2.841e+05 | -2.467e+05 | 0.0002441 | 86 |
| 2025 | oracle_hindsight | lgb_point | -1.013e+05 | -1.133e+05 | -9.248e+04 | 0.0002441 | 86 |


## Unsuccessful, inconclusive and failed analyses

- Q1 skill vs 2025 (ratio of MAE/seasonal-naive): no detectable change in skill against 2025
- Q2 adaptive / frozen MAE: no detectable difference
- Incident in `holdout`: Process stopped on request because the computer was being shut down, not a code failure. holdout_started.json had been written, so 2026 data had been loaded; the last logged step was the lgb_incumbent fit at origin 2026-01-01 (trained on earlier data). No 2026 score, prediction or interval file was written and none was displayed. Rerun from the same freeze with no change to code, model, threshold or metric. The interrupted run's start marker is kept as holdout_started_attempt1.json.
- Incident in `q4`: Q4 and the policy-pair p-values recomputed from the saved daily results with the corrected sign-flip test, as written in ADR-0021 amendment 3 before any 2026 result was seen. No simulation, forecast, model, threshold, difference or interval changed; the original files are kept.

## Limitations

- Ten months of one year are one realization; the comparison with 2025 has one year on each side.
- The 2025 reference uses the recipe selected on 2025: it shows the same model at the same age, not an unseen benchmark.
- Seasonal naive also changes in 2026, so the skill ratio mixes model degradation with changes in week-to-week predictability.
- The policy replay is a simulation from the frozen forecasts, not the behaviour of a real fleet.
