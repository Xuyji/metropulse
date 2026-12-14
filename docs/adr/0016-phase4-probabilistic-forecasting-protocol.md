# ADR-0016: Phase 4 uncertainty quantification: pre-registered evaluation plan

- Status: accepted (pre-registered 2026-12-10, before any Phase 4 result existed)
- Builds on: ADR-0005 (quantile boosting + conformal), ADR-0012 (interval experiments),
  ADR-0013 amendment 5 (one holdout for Phases 1, 2 and 4)

## Context
The current intervals are residual quantiles by horizon and volume segment ("static"). Over
2024–2025 monthly folds they covered 81.7% overall at an 80% nominal level, but only 75.8% near
holidays. No candidate fixed holidays without other costs. Every guarantee these methods
offer assumes something that hourly demand violates: exchangeability, a stationary process, or
a correctly specified distribution. The evaluation is therefore empirical. Each guarantee is
reported next to the assumption it needs.

## Setting
- **Point model for development:** the incumbent LightGBM recipe (tuned parameters, Phase 1
  features), refitted at every month start from 2024-03 to 2025-12. Each refit uses a 364-day
  window, the last 14 days for early stopping, and predicts that month. This gives
  out-of-sample predictions and residuals for 22 months.
- **Evaluation months:** 2025-01 to 2025-12. A method predicting month *m* may use only
  residuals with target dates before the first day of *m*. At horizon h the most recent
  usable residual is at least h hours old.
- **Levels:** central intervals at 50%, 80% (primary) and 95%, plus the median.

## Methods compared
| Id | Method | Notes |
|---|---|---|
| `static` | Empirical residual quantiles by horizon × volume segment, all past residuals | Incumbent (ADR-0012) |
| `qr` | LightGBM quantile regression at 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975; crossings sorted | Fitted for each 2025 month like the point model; no calibration |
| `cqr` | `qr` widened by split-conformal offsets (Romano et al. 2019), one offset per level | Calibration: the previous month's out-of-sample quantile predictions |
| `nb` | Negative binomial: mean = point forecast, dispersion α by volume segment (method of moments on past residuals) | Count model |
| `nb_conformal` | Normalised conformal: score \|r\| / sd, with sd = sqrt(μ(1 + αμ)) | Width scales with the expected count |
| `regime` | Mondrian version of `nb_conformal`. Regimes known at the origin: near holiday (±1 day of a federal holiday or the Phase 2 observances), forecast severe weather (Open-Meteo day-2 forecast ≥ 2.5 mm/h rain or any snow), normal; × horizon | A group with fewer than 500 past scores falls back to the pooled score |
| `geo` | `nb_conformal` with zone-level score quantiles shrunk towards the borough level, weight n/(n + 2,000) | Geographic calibration |
| `aci` | Adaptive conformal inference (Gibbs & Candès 2021) on the `nb_conformal` score, one online level per zone, γ = 0.005. Feedback arrives when the target is observed (h hours later) | γ ∈ {0.001, 0.02} reported as sensitivity only |
| `weighted` | Non-exchangeable conformal (Barber et al. 2023): past scores weighted by exp(−age / 28 days) | |

## Metrics
Each reported overall and by slice:
- empirical coverage minus nominal, at each level;
- mean width;
- mean pinball loss over the seven quantile levels;
- weighted interval score (WIS, Bracher et al. 2021): median plus the 50/80/95% intervals;
- calibration error: mean |coverage − nominal| over the three levels;
- for the count models, the randomised-PIT histogram;
- conditional coverage: the share of zones whose 80% coverage falls outside [75%, 85%].

**Slices:** horizon, borough, volume segment, hour period, near holiday, observed severe
weather (≥ 2.5 mm/h or snow in the GHCNh observations), unusual demand days (citywide trips more
than 15% away from the median of the same weekday over the previous four weeks), and the
configured stress periods. The weather and unusual-demand slices use realised data. They are
evaluation slices, never inputs.

## Selection rule (fixed before results)
A method replaces `static` only if all three hold:
1. Its simultaneous interval (block bootstrap over days, 7-day blocks, Bonferroni over 8
   candidates) for the mean-WIS ratio against `static` lies entirely below 1.
2. Its 80% coverage is within 2 points of nominal, overall and near holidays.
3. No regime slice has 80% coverage more than 5 points worse than `static`.

Among passing methods, the lowest WIS wins. Otherwise `static` stays. The winner is applied to
the frozen Phase 1+2 point model in the single 2026 holdout:
- it is calibrated on that model's own 2025 out-of-sample residuals (monthly refits);
- it is updated through 2026 only with residuals already observed at each forecast time.

## Uncertainty-aware anomaly detection
- **Tail p-value:** each zone-hour gets a two-sided predictive tail p-value from the winning
  method. Conformal methods use the rank among past scores; count models use the randomised
  PIT.
- **Flags:** a zone-hour is flagged if p < 0.01. A zone-day is flagged under Benjamini–Hochberg
  at 5% across zones within each day.
- **Evaluation:**
  - false-alarm rate on ordinary hours, against the nominal 1%;
  - flag rates in the stress periods and severe-weather days;
  - recall on synthetic anomalies injected into 1% of 2025 zone-hours: ×0.5, ×1.5 and ×2 of the
    realised count, labelled as simulated;
  - comparison against a detector without calibrated uncertainty: |residual| > 3 × the zone's
    median absolute residual.

## Accuracy versus calibration
For every method:
- the MAE of its median against its calibration error and WIS;
- separately, the point models from Phase 1 selection, each given `nb_conformal` intervals,
  to show whether a more accurate point model gives better or worse calibrated intervals.

## Guarantees and the assumptions they need (reported, not assumed)
| Method | Guarantee in theory | Assumption that fails here |
|---|---|---|
| split conformal / CQR | marginal coverage ≥ 1 − α in finite samples | exchangeability of calibration and test points (hourly demand is autocorrelated and drifts) |
| Mondrian (`regime`, `geo`) | coverage within each group | exchangeability within the group; regimes are rare, so groups are small |
| weighted conformal | coverage gap bounded by the weighted total-variation distance between calibration and test | the bound is not computable; the weights are a modelling choice |
| ACI | long-run average coverage → 1 − α for any sequence | none for the time average, but nothing conditional (any hour, zone or holiday may be badly covered) |
| quantile regression | none in finite samples | consistency only |
| negative binomial | exact if the model is right | correct mean and dispersion specification |

## Consequences
- Twelve evaluation months contain only a few holidays and severe-weather days, so regime
  results have wide intervals. They are reported with counts.
- The holdout now waits for Phase 4 (ADR-0013 amendment 5).

## Amendments made while building, before any Phase 4 result existed (2026-12-10)
1. **Schedule from the profile.** The first point-model month is the first with a full
   364-day training window (2024-01, not 2024-03), which gives two more months of residual
   history. Evaluation stays 2025-01 to 2025-12. Quantile models run from 2024-12, so CQR has a
   calibration month.
2. **Observed snow.** GHCNh hourly rows give no snowfall amount in the columns kept. The
   observed severe-weather slice is precipitation ≥ 2.5 mm/h, or any precipitation at or below
   0 °C.
3. **Quantile models stop on the quantile loss.** The shared fitter stopped LightGBM on
   absolute error, which suits the median only. Quantile objectives now early-stop on their own
   loss.
4. **Holdout scope.** The holdout supports every residual-based method (`static`, `nb`,
   `nb_conformal`, `regime`, `geo`, `weighted`, `aci`). If `qr` or `cqr` wins, the holdout
   refuses before its start marker. Supporting them would mean refitting seven quantile models
   through 2026, so they are not silently replaced.

   The calibration history for the holdout is the frozen model's own out-of-sample predictions
   for the 2025 evaluation months, one refit per month start. Through 2026, each month uses
   only months already observed.
5. **Fit time excludes system sleep** (see the Phase 1 fit-timing fix), so the cost columns
   are compute time.
6. **History cut at the longest horizon** (code review). "Every residual before the month"
   included the 24 hours before month start, which the month's first 24-hour forecast cannot
   have seen. Calibration history, in development and in the holdout, now ends at month start
   minus the longest horizon. A test rewrites those 24 hours and requires the next month's
   intervals to be unchanged.
7. **Holdout calibration on the adopted cadence** (code review). The 2025 calibration residuals
   now come from the frozen model retrained on the adopted cadence from 2025-01, as it will be
   through 2026. A model refitted every month has smaller errors than one ageing for ten months,
   and intervals calibrated on it would under-cover.
8. **Accuracy versus calibration for the Phase 1 point models** (2026-12-10, before any Phase 4
   result). Phase 1 kept predictions only for each selection fold's 28 test days, so each
   candidate gets `nb_conformal` intervals calibrated on the fold's first 14 days and scored on
   the remaining days. Anomaly tail p-values: conformal variants use the pooled
   `nb_conformal` score rank (exact for `nb_conformal`), `static` the rank within horizon x
   segment, `nb` the randomised PIT, `qr`/`cqr` the PIT of the interpolated quantile function,
   with exponential tails beyond 0.025 / 0.975 whose decay matches the two outermost knots on
   each side (a linear, clipped tail gave p = 0 to ~3% of rows and a 3.2% false-alarm rate on
   correctly specified test data; the exponential tail gives 0.7% against the nominal 1%).

## Deviations found after the results (2026-12-13, independent check)
9. **`weighted` decay.** The table registers exp(−age / 28 days); the code halves the weight every
   28 days. Recomputed with the registered decay, WIS is 6.974 instead of 6.976 and coverage near
   holidays is 69.3%, so the method still fails its rule.
10. **`cqr` calibration window.** It calibrates on the whole previous month and ignores the 24-hour
    cut of amendment 6. With the cut, WIS is 6.797 and near-holiday coverage 73.8%: still fails.
11. Both stay as run. Neither method was adopted, and the 2026 holdout uses `regime` only.
