# Model card: zone-hour demand forecaster (`lgb_flow`)

## Summary

Forecasts accepted ride-hail pickups per NYC taxi zone and hour, 1, 6 and 24 hours ahead.
Adopted in Phase 1 (ADR-0013) over the original tuned LightGBM ("incumbent") and ten other
candidates, refit monthly.

| | |
|---|---|
| Type | Gradient-boosted trees (LightGBM 4.7), Tweedie loss (variance power 1.5) |
| Hyperparameters | The incumbent's, tuned on 2024: 255 leaves, learning rate 0.1, min 1,000 rows per leaf, feature fraction 0.9, L2 1.0; early stopping on a 14-day validation window, at most 1,000 rounds |
| Features | Point-in-time demand lags (origin hour, previous hour, 24 h and 168 h means, same hour last week, 4-week mean of that hour), missing share, citywide demand, median wait, calendar (target hour, weekday, federal holiday), horizon, borough, zone; plus flow-weighted upstream demand at the origin hour and over 24 h (`features.FEATURES` + `phase1.FLOW`) |
| Training window | 364 days before each refit, last 14 days for early stopping |
| Retraining | Monthly (adopted on 2025: ratio 0.991 vs static, simultaneous interval 0.981–0.999) |
| Size and cost | 31.7 MB; 755 s to fit on a full window; 10 ms to score all 263 zones (`phase1/select_costs.csv`, development machine) |
| Code | `phase1.recipe_specs("lgb_flow")`, `boosters.fit_model` |

## Intended use

- Short-term demand forecasts for planning positioning and staffing in a research setting, with
  the prediction intervals in [prediction_intervals.md](prediction_intervals.md).
- Input to the simulated allocation study (Phase 5).

**Not for:** real operations without validation on current data; individual trips, prices or
wait times; zones or periods outside NYC 2023–2025 without re-evaluation.

## Evaluation (2025 selection folds; development data)

Four 28-day folds starting 2025-02-01, 05-01, 08-01 and 11-01, all horizons pooled.

| Slice | MAE `lgb_flow` | MAE incumbent | WAPE `lgb_flow` |
|---|---|---|---|
| All zones | 11.78 | 11.87 | 11.1% |
| Low-volume zones | 1.30 | 1.30 | 37.7% |
| Near holidays | 14.24 | 14.69 | 14.4% |

- **Against the incumbent:** ratio 0.992, Bonferroni-simultaneous interval 0.985–0.998 over 33
  comparisons. A 0.8% gain; the same folds chose the model, so it is optimistic.
- **Against simple baselines:** the incumbent recipe, on the original study's held-out 2025 test
  year, had WAPE 10.3% at 1 h and 0.670× the error of seasonal naive (0.630–0.709).
- **Not adopted:** XGBoost, CatBoost and retuned LightGBM, ensembles, hurdle and zero-inflated
  models, MinT reconciliation, feature selection, and every external-data group (Phase 2).

## Unseen evaluation

Scored once on 2026-01 to 2026-10 (Phase 9, ADR-0021):

- **WAPE** 11.8% without refits and 11.9% with monthly refits (11.1% for the same recipe in 2025); 0.681×
  the error of seasonal naive, against 0.686× in 2025 (ratio 0.993 [0.919, 1.071]).
- **Against the plain LightGBM it replaced:** 1.000 [0.994, 1.006] with monthly refits, 0.996 [0.994, 0.999]
  without. The adopted cadence gave no benefit in 2026.
- **Weak months:** January (WAPE 15.5%) and February (14.0%).

## Limitations and risks

- **Low-volume zones:** WAPE near 38%, mostly Poisson noise; no model reduced it.
- **Holidays** are the weakest regular period (WAPE 14.4%).
- **Structural change:** congestion pricing (2025) and future policy or market changes shift
  demand; monthly refits absorb gradual change, not abrupt breaks.
- **Volume weighting:** citywide metrics weigh Manhattan and the airports most.
- **Fairness:** forecasts used to position vehicles could favour zones that already have high
  recorded demand, because unserved demand is not recorded. The simulation includes a minimum
  service level for low-volume zones for this reason.
- **Data:** zone-level counts only; no personal data.
