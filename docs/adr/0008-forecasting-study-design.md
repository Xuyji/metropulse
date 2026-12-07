# ADR-0008: Forecasting study design

- Status: Accepted
- Date: 2026-12-05

## Context
The project needs evidence on how accurately hourly completed trips per zone can be forecast,
which model families are worth their cost, and how they behave under distribution shift.
Comparisons must not be inflated by tuning on the evaluation data or by leaking the final test.

## Decision
- **Data split.** Development = 2023-01-01..2024-12-31. Final test = calendar 2025, scored once
  by `metropulse research --stage final` after every development decision is fixed.
  `ResearchConfig` rejects any development fold that reaches past `dev_end`.
- **Three disjoint uses of development data.** Hyperparameters are searched on *tuning* folds
  (origins 2024-02/04/06); model families are compared on *selection* folds (2024-08/10/12);
  feature ablation uses two of the selection origins. Each fold: 364-day sliding training window,
  28-day test window, early stopping on the last 14 training days.
- **Direct multi-horizon** forecasts at 1, 6 and 24 h; no recursion.
- **Families:** seasonal naive and 4-week historical median (baselines), Poisson and negative
  binomial GLMs (count models), LightGBM default and tuned (global ML). The final test adds a
  quarterly-refit variant of the tuned LightGBM and NB GLM to study shift.
- **Metrics:** MAE, RMSE, WAPE (undefined when actuals sum to 0), MASE per zone (undefined when
  the in-sample seasonal-naive scale is 0; counted, not dropped silently), mean Poisson deviance,
  and log score for the probabilistic count models.
- **Uncertainty of comparisons:** ratio of summed absolute errors with a 95% circular
  moving-block bootstrap over days (7-day blocks, resampled within each fold).
- **Hierarchy:** coherent bottom-up aggregation to borough and city; no MinT reconciliation,
  because no independent borough/city base forecasts are produced.
- **No advanced temporal or graph model yet.** The brief makes it optional and conditional on
  validated baselines; a graph model also needs the zone adjacency table, which is not built
  (ADR-0007). Revisit after the results show where the tuned GBM fails.
- **Tracking:** every tuning trial, CV fit, ablation fit and final model is an MLflow run in a
  local SQLite store (`data/mlflow/mlflow.db`).

## Consequences
Model selection uses 3 x 28 days of 2024; the final 2025 number is an honest out-of-sample
estimate but a single realization. Compute is bounded by the 364-day window (~6.9M training
rows across three horizons per fit).

## Amendment (2026-12-07): multiple comparisons
The comparison tables hold many bootstrap intervals (19 all-horizon comparisons on the final
test, plus per-horizon rows). Reading each 95% interval on its own inflates false discoveries.
The all-horizon rows are now the headline family and also carry a Bonferroni simultaneous
interval from the same block-bootstrap resamples (`fw_ci_low`/`fw_ci_high`; at least 20 resamples
in each tail). Per-horizon rows stay marginal and are read as exploratory. The tables were
regenerated from the cached predictions (`research --stage compare`): no model was refit and the
final test was not re-run. One claim changed: the count GLMs' edge over the 4-week median is no
longer significant on the final test.

The persistence check (`research --stage persistence`, `final_persistence.csv`) also scores the
2025 targets. It evaluates a fixed baseline that no modeling choice depends on, so it is not a
second look at the test set in the sense of the single-scoring rule above, which applies to
models.
