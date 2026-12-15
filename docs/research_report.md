# MetroPulse: technical research report

**Provenance: actual results** on public NYC TLC HVFHV records, 2023-01..2025-12 (715,550,152
trip records, 715,519,433 accepted). Historical replay, not a live system. Target = accepted
trips per taxi zone per hour (a lower bound on demand: unserved requests are not recorded).
Every number is copied from the result files named in each section; the dataset is described in
[dataset.md](dataset.md), the formulas in [math.md](math.md), the assumptions in
[assumptions.md](assumptions.md) and the provenance of every result in
[provenance.md](provenance.md).

- **Part I** (below): the original forecasting study, ADR-0008. Results in
  `reports/generated/actual/study/research/`.
- **Part II:** follow-up research on the `extended` profile (Phases 1–7), development data
  only. Results in `reports/generated/actual/extended/` (Phase 5, SIMULATED:
  `reports/generated/synthetic/extended/phase5/`).
- **Part III:** the single 2026 scoring (Phase 9). Results in
  `reports/generated/actual/extended/phase9/`.

# Part I: the forecasting study

## Design
- Development 2023-01..2024-12; **final test = calendar 2025, scored once** after all choices were fixed.
- Tuning folds (origins 2024-02/04/06) and model-selection folds (2024-08/10/12) are disjoint;
  364-day sliding window, 28-day test windows, early stopping on the last 14 training days.
- Direct forecasts at 1, 6, 24 h. Comparisons: ratio of summed absolute errors with 95%
  circular block bootstrap over days (7-day blocks within folds). The all-horizon comparisons
  form the headline family (19 on the final test, 13 in CV) and also carry a Bonferroni
  simultaneous interval (`fw_ci_*` in the comparison tables); per-horizon rows are marginal only.
- Forecast question answered: an **operator with its own live feed of completed trips** forecasting
  1-24 h ahead. Features use the panel up to the origin hour. The public TLC files are published
  monthly with a delay, so a forecaster using only public data could not compute these features
  in real time (docs/data_limitations.md).

## Data (development period only)
Hour-of-week explains a median 81% of a zone's hourly variance; residual variance is 3.7x the
mean (overdispersed); citywide autocorrelation 0.81 at 24 h and 0.93 at 168 h. 177 zones
(>= 50 trips/h) carry 93.4% of trips; 9 zones average under 1 trip/h; 2 never had a trip.

## RQ1/RQ3: accuracy and model families (final test 2025, WAPE)
| Model | 1 h | 6 h | 24 h |
|---|---|---|---|
| Seasonal naive | 17.2% | 17.2% | 17.2% |
| 4-week median | 14.5% | 14.5% | 14.5% |
| Poisson GLM | 13.2% | 14.4% | 14.1% |
| Negative binomial GLM | 13.3% | 14.5% | 14.2% |
| LightGBM default | 11.0% | 12.8% | 12.8% |
| LightGBM tuned (Tweedie, 255 leaves) | 10.3% | 12.1% | 12.1% |

- Tuned LightGBM vs seasonal naive: 0.670 [0.630, 0.709]; vs 4-week median 0.796 [0.753, 0.838];
  vs NB GLM 0.823 [0.798, 0.847]; vs default LightGBM 0.944 [0.932, 0.955]. All four hold under
  the family-wise correction. Same ranking in CV (vs seasonal naive 0.632 [0.567, 0.716]).
- **Negative result:** the count GLMs barely beat the 4-week median (Poisson 0.959 [0.923, 0.994]
  marginal), and not after the family-wise correction (simultaneous interval 0.904-1.008); in CV
  even the marginal intervals include 1. A one-hour persistence forecast is worse than seasonal
  naive at every horizon (MAE 20.5 / 62.6 / 25.4 vs 18.2), so it is not a stronger baseline. The NB GLM has a far better log score than Poisson
  (3.95 vs 4.73 at 1 h), so its distribution is better even though its point error is not.
- MASE (median over 261 zones with a defined scale; 2 undefined): seasonal naive 1.01,
  4-week median 0.84, tuned LightGBM 0.65 (1 h) / 0.73 (24 h).
- Compute per fit (6.6-6.9M rows; CV selection folds and the final static fit, `cv_timings.csv`,
  `final_timings.csv`): Poisson GLM 21-23 s, NB GLM 42-48 s, LightGBM default 41-53 s, tuned
  84-138 s (early stopping, so rounds vary by fold). Several tuning trials hit the 1,000-round cap, so they may be under-trained.

## RQ2: where errors are large
- By volume: tuned LightGBM WAPE 11.0% in zones >= 50 trips/h, 17.5% at 10-50, 38.0% at 1-10.
- **Failure:** in near-empty zones the GLMs over-predict (WAPE 8.2-8.7 in the < 1 trip/h segment;
  at EWR ~0.9 trips/h bias against ~14 real trips all year). Default LightGBM does the same at
  EWR (1.9 trips/h). Tiny in trips, large in relative terms; tuned LightGBM and baselines do not.
- Boroughs: Staten Island hardest (17.0% tuned), Bronx easiest (10.9%).
- Coherent bottom-up aggregation: tuned LightGBM WAPE 3.2% citywide and 4.1% by borough at 1 h.

## RQ4: distribution shift
- Congestion-pricing launch (2025-01-05..18): tuned LightGBM 11.2%, same as normal days (11.2%);
  baselines degrade (seasonal naive 23.0%).
- Holidays are the real stress: Thanksgiving 17.5% and year-end 18.7% (tuned) vs 11.2% normal.
- Quarterly refit: 0.991 [0.983, 0.998] for LightGBM (simultaneous interval up to 0.9997: barely) (helps most in December: 13.1% vs 14.0%);
  1.000 [0.998, 1.002] for the NB GLM, whose coefficients barely move (verified: refit
  predictions differ by ~0.7% of volume).

## Attribution and ablation
TreeSHAP (log-link units) is dominated by the 4-week same-hour mean (0.96), then the 7-day mean
(0.34). Ablation (2 folds): removing calendar features costs +11.5% MAE, zone identity +7.0%,
rolling means +4.7%, recent lags +3.7%, seasonal lags +3.2%, city/wait context +1.6%.

## Reproduction (commit `b79a298`)
`metropulse --profile study reproduce` re-ran the tune, cv and final stages from a clean tree, in
a scratch directory, and compared every result table cell by cell with the stored results
(wall-clock columns excluded):
- Tuned hyperparameters identical.
- 33 of 33 tables identical, maximum relative difference 0. This includes the per-trial tuning
  MAE and the boosting rounds per fold.
- Report: `reports/generated/reproduction/b79a298/reproduction.md`.

LightGBM runs with `deterministic=True` and fixed seeds. The GLMs and the seeded bootstrap are
deterministic. Re-scoring 2025 with an unchanged recipe checks reproducibility and selects
nothing (ADR-0012).

## Follow-up experiments on development data (ADR-0012)
After the study, 2025 became a historical benchmark. Two follow-up questions were answered on
2024 data only:
- `metropulse experiments` drops every hour after 2024-12-31 before building features.
- The adoption rules are in `experiments.ADOPT_RULE`, written before the runs.
- Results are in `reports/generated/actual/study/experiments/` (run at `bc68cb0`).

### Low-volume zones
- **Setup.**
  - Folds: the three model-selection folds (origins 2024-08/10/12, 28-day tests).
  - Low-volume zones: mean under 10 trips/h in each fold's training window. 169,344 zone-hours,
    MAE 1.28 trips, WAPE 39%.
  - Reference: the tuned LightGBM's cross-validation predictions.
  - Comparisons: ratio of summed absolute errors with a circular block bootstrap over days, and
    Bonferroni simultaneous intervals over 12 comparisons (6 variants × 2 slices).
- **Variants:**
  - Poisson objective.
  - Spatial pooling: the mean volume of each zone's 6 nearest zones (by centroid) at the
    forecast hour, over 1 h, 24 h and 168 h.
  - A specialist LightGBM trained on low-volume zones only.
  - Hierarchical middle-out: the borough total of the reference forecasts × the zone's 28-day
    share of its borough at the forecast hour.
  - A 50/50 blend of middle-out and the reference.
  - The NB2 GLM.
- **Rule.** Adopt a variant only if its simultaneous interval for the low-volume ratio is
  entirely below 1, and the all-zone interval is not entirely above 1.

| Variant | Low-volume ratio [simultaneous] | All-zone ratio [simultaneous] |
|---|---|---|
| Poisson loss | 1.014 [1.009, 1.019] | 1.003 [1.000, 1.006] |
| Spatial pooling | 0.9995 [0.997, 1.002] | 0.994 [0.988, 0.998] |
| Low-volume specialist | 1.005 [1.001, 1.010] | 1.000 [1.000, 1.000] |
| Middle-out | 1.286 [1.230, 1.334] | 1.003 [1.003, 1.004] |
| Half middle-out | 1.082 [1.056, 1.104] | 1.001 [1.001, 1.001] |
| NB GLM | 1.308 [1.286, 1.331] | 1.229 [1.141, 1.348] |

**Result: nothing adopted.**
- **Noise floor.** The approximate Poisson floor is E|Y − μ| with μ the reference forecast: 1.12
  trips against an observed MAE of 1.28. Under that approximation about 87% of the low-volume
  error is chance. Real counts are overdispersed, so the true floor is probably higher.
- **Middle-out was 29% worse.** Why was not investigated; the experiment only shows that
  borough shares at the forecast hour are a poor substitute for zone-level forecasts here.
- **Spatial pooling** is the one interesting signal: a 0.6% all-zone improvement, mostly in
  zones over 50 trips/h (MAE 15.37 vs 15.48). It was not the pre-registered target, so it is
  recorded as a hypothesis, not adopted.

### Interval calibration
- **Setup.**
  - 13 monthly rolling folds, Dec 2023 to Dec 2024. The tuned LightGBM is refit at each month
    start (364-day window; the first fold has 334 days of history because the data starts
    2023-01), then tested on that month.
  - Each month's 80% band is built only from residuals of earlier months. The first two months
    only provide history, so Feb-Dec 2024 are evaluated: 6,341,982 zone-hours.
  - "Near holiday" = a federal holiday ±1 day.
- **Methods:**
  - Static: residual quantiles per horizon × volume segment, as in the study.
  - Holiday-aware: the static band, widened on near-holiday days by the ratio of holiday to
    normal residual spread in earlier months.
  - Recent month: quantiles from the previous month only, a regime-adaptive variant.
  - Poisson-scaled: quantiles of residual / sqrt(forecast) per horizon.
- **Rule.** Adopt only if the mean interval score falls, holiday coverage moves closer to 80%,
  and overall coverage does not move further from 80%.

| Method | Coverage | Near holiday | Normal days | Mean width | Interval score |
|---|---|---|---|---|---|
| Static | 81.7% | 75.8% | 82.2% | 36.3 | 69.66 |
| Holiday-aware | 82.3% | 84.3% | 82.2% | 37.3 | 69.68 |
| Recent month | 79.9% | 73.9% | 80.4% | 33.7 | 69.57 |
| Poisson-scaled | 81.6% | 72.8% | 82.3% | 32.2 | 61.75 |

**Result: the static band is kept.**
- **Poisson-scaled** has an 11% lower interval score but fails the holiday condition. Its
  coverage is also strongly conditional on volume: 99.0% in zones under 1 trip/h, 77.8% in zones
  over 50. It is narrower where it matters least.
- **Holiday-aware widening** over-corrects.
- **Caveat.** These folds overlap the tuning folds' test months (Feb-Jun 2024), so absolute
  accuracy there is slightly optimistic. The methods are compared on the same residuals, so the
  ranking is unaffected.

## Decision layer across seasons (SIMULATED)
The fleet simulator (ADR-0009) ran on seven windows: fall 2024, Thanksgiving 2024, the year-end
holidays 2024, the congestion-pricing launch 2025, spring, summer and fall 2025. That is 91
days; results are in `reports/generated/synthetic/study/fleet_windows/`, run at `5be3ab9`.
- **Point-forecast LP vs static allocation.** It reduces unmet demand by 1.2-1.7 points in 5 of
  7 windows. Over Thanksgiving the difference is not significant. Over the year-end holidays
  static allocation is better by 0.52 points (0.08-1.01). The cause is the optimizer's
  4-week-median forecast, which misses holiday demand.
- **Scenario LP vs point LP.**
  - Over all 91 days: +0.02 points (-0.05 to +0.09), no effect.
  - Small gains over the holidays (-0.19 and -0.23).
  - A loss during the congestion-pricing launch (+0.50).
  - In the sensitivity grid it helps with cheap repositioning and hurts with expensive
    repositioning.
- **Fleet size.** Each window sizes the fleet for its own calibration period, so unmet levels
  are not comparable across windows.
- **Consistency check.** The fall 2024 window reproduces the original single-window study
  exactly.

## Feature availability and leakage review
| Feature | Known at forecast time? | Note |
|---|---|---|
| Lags, rolling means, same hour last week, 4-week mean | Yes, all at or before the origin hour (`features.py`) | Only to an operator with a live feed; the public files arrive monthly |
| Calendar (hour, weekday, federal holiday) of the target hour | Yes, known in advance | |
| City volume, median wait at the origin | Yes, origin hour | Wait features for trip-level models use the hour *before* the request |
| Spatial pooling (experiment) | Yes, neighbour values at the origin | Missing neighbours are skipped, not zero |
| Zone shares (experiment) | Yes, 28 days up to the origin | |
| Volume segments, MASE scale, CQR offsets | From each fold's training or calibration rows only | |

Tests check this directly:
- `test_features_never_see_the_future` alters every value after the origin and checks that
  the features don't change.
- `test_experiment_inputs_never_include_the_test_period` checks the experiments' cut at the end
  of 2024.

## Threats to validity
- **Selection.** 2025 was scored once for model choice. Later 2025 numbers (the reproduction,
  the persistence check) score unchanged recipes and choose nothing.
- **Small development folds.** In the three 28-day folds, the marginal 95% intervals are about
  ±0.4% wide over all zones and ±0.2% over low-volume zones (spatial-pooling rows), so smaller
  effects cannot be resolved.
- **Data.** Completed trips are a censored view of demand. Two companies only. Zone-level
  aggregation hides within-zone variation.
- **Pooled metrics** are dominated by busy Manhattan, Brooklyn and Queens zones. Per-segment and
  per-borough tables are reported for that reason.

## Limits of Part I
One final period (a single realization). Accepted trips understate demand. Part II tested the
items this study left open (gradient-boosting libraries, graph features, MinT reconciliation,
external data); see below.

# Part II: follow-up research (Phases 1–7)

2025 had already been scored in Part I, so it became the selection period; 2026-01..10, published
later, is the unseen test (ADR-0013). Each phase's rule was written before its results existed.

## Phase 1: model families and retraining (ADR-0013)

Four 28-day selection folds in 2025, all horizons pooled; ratio of summed absolute errors against
the incumbent (Part I's tuned LightGBM, refit per fold) with Bonferroni-simultaneous intervals
over 33 comparisons (11 candidates × 3 slices). `phase1/select_comparisons.csv`.

| Candidate | MAE ratio vs incumbent [simultaneous] |
|---|---|
| Incumbent + flow-graph features (`lgb_flow`) | **0.992 [0.985, 0.998]** |
| Incumbent + k-nearest-zone features | 0.995 [0.993, 0.997] |
| Stacked ensemble | 0.998 [0.992, 1.004] |
| Hurdle model (low-volume zones) | 1.000 [1.000, 1.000] |
| Zero-inflated Poisson GLM | 1.001 [1.001, 1.001] |
| XGBoost, Optuna | 1.002 [0.994, 1.013] |
| LightGBM, Optuna | 1.003 [0.999, 1.007] |
| Equal-weight ensemble | 1.003 [0.995, 1.011] |
| SHAP feature selection | 1.024 [1.001, 1.053] |
| MinT reconciliation | 1.026 [1.006, 1.075] |
| CatBoost, Optuna | 1.061 [1.042, 1.080] |

- **Adopted:** `lgb_flow`, the lowest all-zone MAE among candidates passing the rule. The gain is
  0.8%, and the same folds chose it, so the estimate is optimistic. MAE 11.78 vs 11.87; near
  holidays 14.24 vs 14.69; low-volume zones unchanged (1.30).
- **Negative results:** retuning LightGBM, XGBoost and CatBoost (unequal search budgets, recorded
  in ADR-0013), ensembles, hurdle and zero-inflated models, MinT reconciliation and SHAP-based
  feature selection did not beat the incumbent.
- **Retraining cadence** (2025, `phase1/drift_summary.json`): monthly refits 0.991
  [0.981, 0.999] and quarterly 0.991 [0.979, 0.9995] against a static model; error-triggered
  refits never triggered (1.000). Monthly adopted.

## Phase 2: external data (ADR-0014)

Each feature group added to the incumbent LightGBM recipe (as registered; not to the adopted
`lgb_flow`, so external data was never tested on top of it), same folds, Bonferroni over 8 groups
(`phase2/ablation_comparisons.csv`, all zones):

| Group | MAE ratio [simultaneous] |
|---|---|
| Sports schedules | 0.999 [0.994, 1.003] |
| Permitted street events | 1.002 [0.995, 1.011] |
| Extended calendar | 1.005 [0.972, 1.035] |
| Transit alerts | 1.013 [1.004, 1.025] |
| Airport flights | 1.019 [1.008, 1.027] |
| Weather forecasts | 1.044 [1.020, 1.072] |
| Congestion-zone entries | 1.049 [1.032, 1.072] |
| Observed weather | 1.083 [1.043, 1.141] |
| All groups | 1.084 [1.059, 1.114] |
| Weather oracle (actual weather at the target hour; diagnostic only) | 1.030 [1.005, 1.057] |

**Nothing adopted.** Giving the model the observed weather at the target hour also made it worse,
so forecast quality alone does not explain the failure. That diagnostic is narrower than perfect
knowledge: it holds temperature, precipitation and snow depth only, and 23% of precipitation and
98% of snow-depth values are missing (`phase2/coverage.csv`). The likely reason: with 364 days of training, weather
columns act as proxies for season and regime and add variance; the demand lags already carry
most of what weather explains. This is a hypothesis, not a tested result.

**Registered but not built:** the NYC public-school calendar and the Port Authority monthly
passenger counts. The calendar and airport results therefore say nothing about school days or
passenger totals (ADR-0014, amendment 7).

## Phase 3: congestion pricing (ADR-0015)

Summary only; the full report is [policy_report.md](policy_report.md). Toll-zone pickups fell
14.3% relative to outer-borough controls after 2025-01-05, but the pre-registered rule labels this
a difference-in-differences association: parallel trends are rejected, and a placebo start a year
earlier already shows −9.3%. Estimators that use the earlier path find −10% to no change; the
synthetic control among them fits the toll zone worse than most placebo zones before the charge.

A separate pre-registered extension to October 2026 gives −18.7% with the same three conditions
failing. The gap widened by 11.5% (95% CI 10.6% to 12.5%) from 2025 to 2026, about as fast as it
did from 2023 to 2024, before the charge. The longer period does not separate the charge from that trend.

## Phase 4: prediction intervals and anomalies (ADR-0016)

Twelve monthly folds in 2025, 6,910,062 zone-hour forecasts; eight interval methods against the
static residual band (`phase4/overall.csv`):

| Method | 80% coverage | 80% width | WIS ratio vs static [simultaneous] |
|---|---|---|---|
| Static (reference) | 80.2% | 34.2 | 1 |
| Normalised conformal | 80.3% | 37.5 | 0.915 [0.911, 0.922] |
| **Mondrian by regime (`regime`)** | **80.3%** | **37.7** | **0.908 [0.905, 0.912]** |
| Geographic shrinkage | 80.6% | 38.8 | 0.908 [0.903, 0.915] |
| Time-weighted conformal | 80.0% | 37.3 | 0.915 [0.911, 0.921] |
| Negative binomial | 89.1% | 46.5 | 0.930 [0.924, 0.937] |
| Quantile regression | 75.0% | 36.2 | 0.892 [0.885, 0.899] |
| Conformalised QR | 80.0% | 37.0 | 0.892 [0.885, 0.898] |
| Adaptive conformal | 79.9% | 54.3 | 1.290 [1.133, 1.503] |

- **Adopted:** `regime`, the only method meeting all three conditions (better score, calibrated
  overall and near holidays, no regime worse than static). Near holidays it covers 79.2%
  against static's 72.6%. Model card: [model_cards/prediction_intervals.md](model_cards/prediction_intervals.md).
- **Anomaly flags** (p < 0.01): 0.65% of ordinary zone-hours flagged against a nominal 1%.
- **Accuracy and calibration are related for point models:** across 12 Phase 1 candidates, the
  Spearman correlation between MAE and interval calibration error is 0.61.

## Phase 5: forecast-driven fleet allocation (SIMULATED, ADR-0017)

> SIMULATED: assumed fleet, costs and capacities replayed on historical completed-trip demand.
> Differences are model what-ifs, not observed business impact.

Eleven planners on 86 days in seven 2025 windows (82 simulation tasks). The decision rule was fixed in advance: adopt the cheapest planner whose paired daily
cost against `lgb_point` has a 95% interval below zero and p ≤ 0.05/9 (Bonferroni over nine
candidates). Intervals: cluster bootstrap over 13 window-weeks. p-values: cluster sign-flip test,
exact over all 2^13 = 8,192 sign patterns, so the smallest attainable p is 2/8,192 ≈ 0.00024.

The p-values were first published from a random draw of sign patterns (0.0001 to 0.0008). They were
replaced by exact ones after a code review. All 82 simulations were rerun on the corrected code and
reproduced the first run exactly, apart from solver timings; costs, intervals and the adopted
planner did not change. Phase 9 ran on the planner choice frozen from the first version, so the
hash in its freeze record matches `phase5_summary.json` at commit `4be042c` (with Windows line endings), not the current file.

| Planner | Mean daily cost | Unmet rate | Paired cost vs `lgb_point` [95% CI] | p |
|---|---|---|---|---|
| Hindsight, multi-period (benchmark, knows demand) | 1,645,356 | 0.225 | not a policy | |
| **`lgb_point_mp` (adopted)** | **1,744,079** | **0.241** | **−37,034 [−43,051, −32,670]** | **0.0002** |
| `lgb_stochastic` | 1,780,918 | 0.249 | −194 [−5,068, 5,573] | 0.948 |
| `lgb_point` (reference) | 1,781,112 | 0.248 | 0 | |
| `lgb_cvar` | 1,804,029 | 0.251 | +22,917 [13,967, 33,057] | 0.0002 |
| `median_4wk` | 1,835,242 | 0.257 | +54,130 [25,005, 93,915] | 0.0002 |
| `lgb_robust_box` | 1,849,062 | 0.260 | +67,949 [60,966, 75,417] | 0.0002 |
| `seasonal_naive` | 1,864,979 | 0.261 | +83,867 [52,270, 121,259] | 0.0002 |
| `lgb_robust_minimax` | 1,869,698 | 0.258 | +88,586 [69,681, 110,050] | 0.0002 |
| `static_historical` | 1,943,024 | 0.268 | +161,911 [152,713, 172,759] | 0.0002 |

- **Adopted:** the rolling multi-period LP on LightGBM point forecasts, 2.1% cheaper per day
  than the single-period LP on the same forecasts and 10.2% cheaper than static allocation. It
  stays 6.0% above the multi-period hindsight benchmark.
- **Negative results.** The two-stage stochastic LP was no better than the point LP (H3,
  p 0.95). CVaR, box-robust and minimax planners all cost more: under these assumed costs,
  insuring against forecast error paid less than it cost. The stochastic multi-period LP ran
  only on 21 stress days because of its runtime (14 and 23 s mean per planned hour in two
  runs on a PC that was also doing other work). H7, its comparison
  with the stochastic LP, **could not be tested as designed**: 21 days form 3 clusters, so the
  smallest attainable p is 2/8 = 0.25. Its estimate (−25,407 per day) favours the multi-period
  version, but the evidence is uninformative, not negative.
- **Accuracy carries over.** LightGBM had lower MAE than the 4-week median on every day and
  lower simulated cost on 90% of days; the daily differences correlate (Spearman 0.72 [0.47,
  0.89]).
- **Limits.** One assumed fleet and cost structure; the generated report varies planning
  horizon, scenario count, repositioning cost and service floor on the stress days. Demand is completed trips, so demand that was never served is invisible.

Full tables, stress days, Pareto sweeps and all Holm-corrected hypotheses:
`reports/generated/synthetic/extended/phase5/phase5_report.md`.

## Phase 6: monitoring, lifecycle and quality gates (ADR-0018)

A historical replay: thresholds set on 2024 weeks, behaviour measured on 2025, with a budget of
one false alert per 26 weeks per family (3.85% of family-weeks). `phase6/phase6_monitor.json`,
`phase6/gates.json`, `phase6/phase6_lifecycle.json`.

| Alert family | 2024 (calibration) | 2025 (evaluation) |
|---|---|---|
| Data completeness | 0.0% | 0.0% |
| Interval coverage | 5.7% | 2.0% |
| Prediction drift (PSI) | 5.0% | 2.0% |
| Feature drift (PSI) | 4.7% | 3.9% |
| Feature missingness | 9.3% | 7.8% |
| Concept drift (CUSUM on daily skill) | 7.0% | 7.8% |

- **Training–serving skew:** 0 mismatches between the training features and features
  recomputed one row at a time from history (after fixing a zone-alignment bug the first
  real-data run exposed; Phase 10 audit finding 7). Schema compatible.
- **Concept drift:** 3 CUSUM alarms on daily skill in each period; no significant change point
  in 2025 (permutation p = 0.18). All six alarms are in the direction of *lower* error relative
  to seasonal naive. The registered test is two-sided, so it flags any change; none of these
  alarms shows the model getting worse.
- **Champion–challenger:** the Phase 1 recipe `lgb_flow` beats the incumbent on the 2025 replay
  (0.991, family-wise upper bound 0.996), with no slice worse.
- **Quality gates at the end of 2025: 6 of 7 pass.** (First published as 5 of 7: the gate read the
  most severe month, November, as the last one. December passes, 33.8 against 38.6.)
  - *Coverage* (last 4 weeks) fails: 77.5%, 78.2%, 77.8% and 70.9% in the year-end holiday week. The
    regime intervals treat only the days around a federal holiday as holiday, not the whole week
    between Christmas and New Year.
- **Monthly validity alerts** (29% of 2024 months, 17% of 2025 months, above budget): driven by the share of trips whose recorded duration disagrees with
    dropoff minus pickup by over 5 minutes. It spikes every March and November, 2023 to 2025,
    because wall-clock time jumps at the daylight-saving change. A known calendar artifact, not
    a data fault; the frozen thresholds were not retuned after seeing it.
- **Above-budget families:** missingness and concept drift alert more often than 3.85% in both
  years, so their thresholds are too tight for these series.

## Phase 7: analytics engineering (ADR-0019)

Incremental per-month warehouse builds keyed on file, SQL and engine version; order-insensitive
fingerprints; a point-in-time validation of the feature pipeline; a generated lineage registry
([lineage.md](lineage.md)); and a benchmark harness (`benchmarks/phase7.py`) that measures peak
memory per case and compares DuckDB with PySpark in local mode. Measured results:
[benchmarks.md](benchmarks.md).

# Part III: the 2026 out-of-time test (Phase 9, ADR-0021)

January to October 2026, 5,755,755 forecasts over 304 days, scored once with a configuration frozen
beforehand: model, retraining cadence, interval method, allocation policy, monitor thresholds and
the source tree were hashed first. Full report: [phase9_report.md](../reports/generated/actual/extended/phase9/phase9_report.md).

## Confirmatory questions (Holm, family-wise 5%)

| Question | Estimate [95% CI] | p | Holm p | Reading |
|---|---|---|---|---|
| Q1 Skill against 2025 (ratio of MAE / seasonal-naive MAE) | 0.993 [0.919, 1.071] | 0.839 | 0.839 | No detectable change |
| Q2 Monthly refits against the static model (MAE ratio) | 1.004 [1.000, 1.008] | 0.077 | 0.230 | No detectable difference |
| Q3 Coverage of the 80% interval | 79.4% [77.9%, 80.7%] | 0.415 | 0.831 | Consistent with 80% |
| Q4 Daily cost, `lgb_point_mp` minus `static_historical` (SIMULATED) | −200,285 [−211,117, −189,719] | 0.0020 | 0.0078 | Still cheaper than the no-forecast plan |

"No detectable change" is not "no change": the Q1 interval still allows a loss of skill of 7%.

**Q4's p-value was corrected after the run.** The frozen code reported 0.0001 (Holm 0.0004). A
sign-flip test on ten window-weeks cannot give less than 2/2^10 = 0.00195; an error in the tie
tolerance let it. The correction was written into ADR-0021 before any 2026 result was seen,
applied to the saved daily costs, and logged as an incident. Estimate, interval and conclusion did
not change. Both versions are in `phase9/q4_correction.json`.

## What changed and what did not

- **Raw error rose, relative skill did not.** The static model's WAPE went from 11.1% (2025
  reference, same recipe a year earlier) to 11.8%; seasonal naive went from 16.2% to 17.4%.
- **The rise is mostly two months.** January 2026 had WAPE 15.5% against 12.8% a year earlier,
  February 14.0% against 10.5%. From March to October the ratio to 2025 lay between 0.95 and 1.04.
  Interval coverage was 72.4% in January and 75.2% in February, 79% or more afterwards.
  The cause was not investigated, so none is claimed.
- **No systematic bias.** Total forecast demand was 0.2% below the total observed, while monthly demand
  ran 2.6% to 8.0% above 2025.
- **Retraining did not pay.** Monthly refits 1.004 [1.000, 1.008] and quarterly 1.003
  [1.001, 1.006] against static; quarterly is slightly *worse*. Error-triggered refits never triggered. In 2025 monthly refits
  gained 0.9%, but 0.2% without December, and 2026 has no December yet.
- **Against the incumbent** (the pre-registered holdout comparison, Bonferroni over four): the
  adopted model on its adopted monthly cadence **was no better** than the plain LightGBM, 1.000
  [0.994, 1.006]. Left unrefitted, it was 0.4% better, 0.996 [0.994, 0.999], about half the gain
  estimated on the folds that selected it.
- **Calibration source.** Adding each observed 2026 month to the calibration data gave 79.4% coverage
  against 78.7% with calibration frozen at 2025, and nearly the same interval score (7.621
  against 7.628).
- **Monitoring.** All thresholds were those of 2024. Every alert fell between 5 January and the week
  of 9 March: concept drift in 11.9% of weeks, coverage 7.1%, feature drift and missingness 4.8%
  each, against a budget of 3.8%. Monthly feature PSI did not track monthly error
  (Spearman −0.20, ten months, descriptive).
- **Allocation (SIMULATED).** On 70 days in five 2026 windows the adopted planner cost 9.7% less
  than static allocation and 2.1% less than the single-period planner, close to 2025.

## Incidents and limits

- **The scoring was started twice.** The first run was stopped when the computer was shut down, after
  the 2026 data had been loaded and before any score or prediction was written or shown. It was rerun
  from the same freeze without changes. Both incidents are in `phase9/incidents.json`.
- **First-day overlap.** About 1.5% of test rows come from a model refitted on data up to a day past the forecast
  time (ADR-0021 amendment 4). It slightly favours the refitted model in Q2, which still did not win.
- **One period.** Ten months of one year are one realization, compared with one earlier year on which the
  recipe was selected.
