# ADR-0013: Phase 1 advanced forecasting, a pre-registered protocol

- Status: Accepted (written before any Phase 1 result existed)
- Date: 2026-12-08

## Context
The forecasting study (ADR-0008) tuned one LightGBM on 2024 folds and scored 2025 once; 2025 is
now a historical benchmark (ADR-0012). Phase 1 asks whether more complex forecasting earns its
cost:
- other gradient-boosting libraries (XGBoost, CatBoost) and a larger Optuna search;
- hierarchical reconciliation across zone, borough and city;
- spatial and graph features;
- hurdle and zero-inflated models for low-volume zones;
- ensembles of out-of-sample predictions;
- feature selection and stability, and feature interactions;
- drift and adaptive retraining.

TLC has since published January-October 2026. Nothing in this project has seen those months,
so they can serve as a genuinely unseen test period.

## Decision

**Data and periods (`extended` profile, 2023-01 to 2026-10).**

| Period | Use | Origins / range |
|---|---|---|
| 2024 | Optuna hyperparameter search only | folds at 2024-03-01, 06-01, 09-01 (28-day tests) |
| 2025 | Model selection, drift and cadence experiments | folds at 2025-02-01, 05-01, 08-01, 11-01 (28-day tests); monthly refits for drift |
| 2026-01 to 2026-10 | Unseen evaluation, scored once after every choice below is frozen | static model trained through 2025-12-31, plus the chosen retraining cadence |

- **Original 2025 results:** they stay as published.
- **Re-use of 2025:** Phase 1 uses 2025 for selection, which is allowed because 2025 no longer
  serves as a test.
- **Features:** every model uses the existing point-in-time features (docs/research_report.md,
  feature availability). New graph features use only values at or before the forecast origin.
- **Static graph weights:** they come from 2023-01 to 2023-03 trips, before every test window.

**Incumbent.** The original tuned LightGBM recipe (Tweedie, parameters from the study's
`best_params.json`), refit on each fold.

**Candidates.**
- **Gradient boosting:**
  - LightGBM, XGBoost and CatBoost, each tuned with Optuna: TPE sampler seeded from config,
    median pruning across folds.
  - Objective: mean MAE over the three 2024 folds.
  - Trials per library: LightGBM 40, XGBoost 30, CatBoost 20, each with a 25% row sample of the
    training window. The sample is fixed by seed; validation and test rows are not sampled.
- **Graph features:** the incumbent with (a) geographic k-nearest-neighbour means and (b)
  flow-weighted upstream demand from the origin-destination matrix.
- **Low-volume models:** a hurdle model (P(y > 0) × E[y | y > 0]) for zones under 10 trips/h, and
  a zero-inflated Poisson GLM. The zero-inflated model counts as appropriate only if the
  observed zero share exceeds the Poisson-implied share given the forecasts.
- **Ensembles:** the equal-weight mean of the three tuned libraries; and stacking with
  non-negative weights summing to 1, learned on earlier folds' out-of-sample predictions and
  applied to later folds.
- **Hierarchy:** zone, borough and city base forecasts reconciled with MinT (shrinkage
  covariance from validation-window residuals), compared with bottom-up at every level.
- **Feature selection:** the incumbent without features whose SHAP share is below 1% in every
  selection fold.

**Comparisons.**
- Statistic: ratio of summed absolute errors against the incumbent, all horizons pooled.
- Uncertainty: block bootstrap over days (7-day blocks, within folds), with Bonferroni
  simultaneous intervals over every candidate × {all zones, low-volume zones, near-holiday days}.

**Adoption rule** (applied mechanically, in `phase1.ADOPT_RULE`):
1. The simultaneous interval for the all-zone MAE ratio lies entirely below 1.
2. Neither the low-volume nor the near-holiday interval lies entirely above 1.
3. **Complexity penalty:** if the candidate's fit time exceeds 3× the incumbent's, its
   all-zone simultaneous interval must lie entirely below 0.99 (a gain of at least 1%).
4. Among candidates that pass, the lowest all-zone MAE wins. If none passes, the incumbent stays.

**Retraining cadence.** Over 2025, compare static (trained at 2025-01-01), quarterly, monthly
and error-triggered retraining of the winning recipe. A more frequent cadence is adopted only if
its simultaneous interval against static lies entirely below 1.

**Unseen evaluation.** The frozen winner with its adopted cadence, the incumbent, seasonal naive
and the 4-week median are scored on 2026-01 to 2026-10 exactly once. Results are reported
whatever they show.

**Also reported for every candidate:**
- fit time and inference latency (263-row batch, p50);
- model size;
- interpretability (native SHAP support);
- robustness (fold-to-fold spread, holiday and borough slices).

**No deep learning.** Nothing in the current results shows a gap that a sequence model would
plausibly close more cheaply.

## Consequences
- The 25% subsample makes Optuna feasible on CPU but can favour settings that suit smaller
  data. Selection-fold refits use all rows, which keeps that bias out of the comparison.
- Ten months of 2026 is one realization; a single unseen period cannot rule out luck.
- If nothing is adopted, Phase 1 still produces the evidence that the incumbent is adequate.

## Amendments made before any search or selection result existed (2026-12-08)
Timed on the first tuning fold (6,626,022 training rows; one fit at a fixed mid-range setting):

| Library | 25% sample | Full data | Rounds | Test MAE |
|---|---|---|---|---|
| LightGBM (incumbent parameters) | 42 s | 123 s | 999 / 979 | 12.60 / 12.35 |
| XGBoost (depth 8, eta 0.1) | 99 s | 325 s | 1000 / 1000 | 12.74 / 12.53 |
| CatBoost (depth 8, lr 0.1) | 244 s | 861 s | 996 / 1000 | 13.10 / 13.03 |

1. **CatBoost early stopping.** CatBoost reports MAE on the raw (log) scale for Tweedie and
   Poisson losses. A first timing run therefore stopped after 60 trees (MAE 14.4). For those
   losses CatBoost now stops on its own deviance; LightGBM and XGBoost stop on count-scale MAE.
   The early-stopping criteria differ, and every library's chosen rounds are reported.
2. **CatBoost trial budget: 12, not 20.** At 244 s per fit and three folds, 20 trials would take
   about 4 hours. The cut is made on cost, before any result. The unequal search budget
   (LightGBM 40, XGBoost 30, CatBoost 12) puts CatBoost at a disadvantage, and the report says so.
3. **Round cap binding.** The shared 1,000-round cap binds for LightGBM and XGBoost at a 0.1
   learning rate. It stays part of the equal compute budget, and rounds are recorded for every
   fit.

## Amendment made before any holdout result existed (2026-12-09)
4. **One holdout for Phases 1 and 2.** Phase 2 (ADR-0014) changes the model after Phase 1. If
   2026 were scored now, Phase 2 would have no unseen period left, because TLC's next month
   appears only around late January 2027. The 2026-01..2026-10 period is therefore scored once,
   after both phases' choices are frozen. The holdout stage refuses to run until the Phase 2
   decision file exists. Nothing about 2026 had been computed when this was decided.
5. **The holdout also waits for Phase 4** (2026-12-10). The interval method chosen under ADR-0016
   is frozen before the single scoring of 2026 and reported there next to the point forecast.
   The Phase 3 extension with 2026 trips runs only after the holdout has been scored. No 2026
   value had been computed when this was decided.
6. **Phase 5 adds no holdout choice** (2026-12-10). The fleet-allocation policies (ADR-0017)
   are selected on 2025 simulations. Their 2026 simulation runs only after the holdout has been
   scored, from the holdout's forecasts, and is reported as an extension. No 2026 value had been
   computed when this was decided.
7. **Phase 6 adds no holdout choice** (2026-12-10). Monitoring thresholds are set on 2024 and
   checked on 2025 (ADR-0018). Replaying the monitor on 2026 runs only after the holdout has
   been scored, as an extension. No 2026 value had been computed when this was decided.
8. **Phase 9 extends the holdout** (2026-12-12). ADR-0021 adds a written freeze with decision
   hashes and a saved static model, a 2025 reference at the same model age, shift measurement,
   frozen versus adaptive intervals and the 2026 policy replay. All of it reads the same single
   scoring. No 2026 forecast, error or interval had been computed when this was decided.
