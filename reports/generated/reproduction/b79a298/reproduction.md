# Reproduction of the forecasting study at `b79a298`

- Stages re-run: tune, cv, final (ablation and EDA not re-run), at commit `b79a298`, tree dirty at start: False.
- Compared with the stored results by the code at commit `c189a3e` (dirty: False).
- Tuned hyperparameters identical: True.
- Tables identical: 33 of 33 (wall-clock columns excluded; every other cell compared).

| Table | Identical | Max relative difference | Note |
|---|---|---|---|
| cv_borough.csv | True | 0 |  |
| cv_comparisons.csv | True | 0 |  |
| cv_fold.csv | True | 0 |  |
| cv_fold_horizon.csv | True | 0 |  |
| cv_hierarchy.csv | True | 0 |  |
| cv_horizon.csv | True | 0 |  |
| cv_hour_period.csv | True | 0 |  |
| cv_log_score.csv | True | 0 |  |
| cv_mase.csv | True | 0 |  |
| cv_overall.csv | True | 0 |  |
| cv_segment.csv | True | 0 |  |
| cv_stress.csv | True | 0 |  |
| cv_timings.csv | True | 0 | wall-clock columns not compared: fit_seconds, total_seconds, predict_seconds |
| cv_zone.csv | True | 0 |  |
| final_borough.csv | True | 0 |  |
| final_comparisons.csv | True | 0 |  |
| final_fold.csv | True | 0 |  |
| final_fold_horizon.csv | True | 0 |  |
| final_hierarchy.csv | True | 0 |  |
| final_horizon.csv | True | 0 |  |
| final_hour_period.csv | True | 0 |  |
| final_log_score.csv | True | 0 |  |
| final_mase.csv | True | 0 |  |
| final_month.csv | True | 0 |  |
| final_overall.csv | True | 0 |  |
| final_segment.csv | True | 0 |  |
| final_shap.csv | True | 0 |  |
| final_stress.csv | True | 0 |  |
| final_timings.csv | True | 0 | wall-clock columns not compared: fit_seconds, total_seconds, predict_seconds |
| final_week.csv | True | 0 |  |
| final_zone.csv | True | 0 |  |
| tuning_summary.csv | True | 0 |  |
| tuning_trials.csv | True | 0 | wall-clock columns not compared: fit_seconds |
