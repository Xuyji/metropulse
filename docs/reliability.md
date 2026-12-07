# Probabilistic forecasting and reliability: methods

Code: `features.py` (point-in-time features), `models.py` (LightGBM quantile models),
`intervals.py` (crossing, CQR, metrics), `monitoring.py`, `reliability.py` (the run),
`report.py` (observability report). Results: `reports/generated/actual/<profile>/reliability/`.

## Targets

- **Demand:** completed HVFHV trips per pickup zone per wall-clock hour, forecast from an
  origin hour *o* for target hour *o + h*, h in `model.horizons` (1 and 24 h).
  Completed trips are a lower bound on demand (docs/data_limitations.md).
- **Wait time:** seconds from request to pickup for one completed trip, predicted from the hour
  *before* its request hour, so only data up to that origin is used
  (`build_wait_features`; `test_wait_features_never_see_the_request_hour`).

## No future information

- Every feature uses panel values at hours ≤ origin, plus calendar facts of the target hour
  that are known in advance (hour, weekday, federal holiday). `test_features_never_see_the_future`
  overwrites every value after the origin and asserts the features do not change.
- Splits are by target date: train ≤ `train_end` < calibration ≤ `calib_end` < test. The model
  is fit on train only, conformal offsets on calibration only, and the test period is scored once.
  The model is **not** retrained during the test period, so drift shows up in the numbers.
- Volume segments (zone mean trips/hour) use training rows only.
- No weather or event data is used. Observed historical weather would leak information a real
  forecaster would only have as a (worse) forecast, so it is deliberately absent.

## Quantiles, crossing, calibration

1. One LightGBM quantile model per level (0.1, 0.5, 0.9), giving a nominal 80% interval.
2. **Crossing:** independent quantile models can cross. The rate is measured on raw predictions,
   then fixed by sorting each row (monotone rearrangement, which never increases pinball loss;
   tested).
3. **Conformalized quantile regression (CQR):** on the calibration month, score
   s = max(lower − y, y − upper); widen (or narrow, if negative) both ends by the
   ⌈(n+1)(1−α)⌉-th smallest score. Variants compared on test:
   `uncalibrated`, `cqr_global`, and `cqr_by_horizon_segment` (one offset per horizon ×
   volume segment). Counts are clipped at 0 *after* calibration. A group too small for the
   requested level (fewer than 4 rows at 80%) uses the global offset; a calibration set too
   small overall is an error, never an infinite interval.
4. **Discreteness:** LightGBM's quantile leaves are empirical quantiles, so on integer counts
   the predictions and scores are often whole numbers. An integer interval with inclusive ends
   over-covers, and the conformal offset can be exactly 0. This is visible on the 1%-sampled
   `small` profile and is reported, not hidden.

## What the coverage numbers mean

Split-conformal coverage is guaranteed only if calibration and test points are exchangeable.
Hourly demand is autocorrelated, seasonal and shifts over time (e.g. Manhattan congestion
pricing from 2025-01-05), so **the guarantee does not apply**. The reports give *observed*
coverage on a later period, by slice, and never claim a guarantee.

## Aleatoric vs epistemic uncertainty

- *Aleatoric*: irreducible randomness in the outcome given the inputs (two identical Tuesday
  8 am hours still differ). The quantile models estimate the conditional spread of the outcome,
  which mostly reflects this, but also absorbs model misspecification.
- *Epistemic*: uncertainty about the model itself (limited data, unseen conditions). **No method
  here estimates it.** No ensembles, Bayesian posteriors or bootstrap refits are used.
  CQR rescales intervals to hit a coverage target on calibration data; it does not separate the
  two sources.
- Proxies for "do not trust this output" that *are* implemented: feature drift (PSI) against
  training, missing inputs, quantile crossing before repair, residual anomalies, and slice
  coverage gaps. They flag *when* outputs are unreliable; they do not quantify epistemic
  uncertainty.

## Slices

Coverage, width, interval score, pinball and MAE by horizon, volume segment, borough, service
zone (Yellow/Boro/Airports/EWR), hour-of-day band, weekday/weekend, stress period, zone, and
week. Wait-time slices also cover platform license (HV0003, HV0005).

## Stress tests

`stress_periods` in each profile name unusual historical windows inside the test period
(pilot: year-end holidays 2024-12-21..2025-01-01, congestion-pricing launch 2025-01-05..18).
They are evaluated as slices against the rest of the test period.
