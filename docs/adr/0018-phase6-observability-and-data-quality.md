# ADR-0018: Phase 6 model observability and data quality: pre-registered monitoring plan

- Status: accepted (pre-registered 2026-12-10, before any Phase 6 result existed)
- Builds on: ADR-0011 (operational hardening), ADR-0016 (2024–2025 out-of-sample forecasts and
  intervals), ADR-0013 (single holdout). Supersedes the fixed thresholds of docs/monitoring.md
  for the extended profile; the pilot reliability monitor is kept as a historical benchmark.

## Context
The current monitor (`monitoring.py`) uses conventional thresholds: PSI 0.10 / 0.25, ±5
coverage points, +20% pinball. The docs say so: they are not derived from this data. TLC data
arrive months late, so monitoring here is a **historical replay**, never a live feed.

## What is monitored
- **Model in production (replay):** the incumbent LightGBM refitted at each month start
  (Phase 4 point files), 2024-03 to 2025-12, every hourly origin, horizons 1, 6 and 24.
- **Windows:** calendar weeks (Monday start) by target time.
- **Calibration period (thresholds):** the 43 full weeks starting 2024-03-04 to 2024-12-23,
  and days 2024-03-04 to 2024-12-29 for daily series; interval coverage starts 2024-05 (it
  needs two months of residuals).
- **Evaluation period (alert behaviour, validation experiments):** the 51 full weeks starting
  2025-01-06 to 2025-12-22, and days 2025-01-01 to 2025-12-31.
- **Reference distribution:** the 364-day training window of the model active that week.

## Statistics compared (feature and prediction drift)
For each numeric model feature and week: PSI (10 reference-quantile bins), Jensen–Shannon
divergence (same bins, base 2), Wasserstein-1 divergence scaled by the reference standard
deviation, and the two-sample Kolmogorov–Smirnov statistic D. KS p-values are not used: with
~44,000 dependent zone-hours a week every p-value is tiny. Predictions: the same statistics
per horizon, against the previous four weeks of predictions.

## Thresholds: from historical variability and an alert budget
- **Operational requirement:** each signal family may raise at most **one false alert per 26
  weeks** (α = 1/26 per family-week). Eight families give about one false alert a month in
  total, which a weekly review can absorb.
- **Standardisation:** each feature's log statistic becomes a robust z-score using its
  calibration-week median and MAD.
- **Multiple testing across features:** the family statistic is the **maximum** z over
  features (max-statistic control of the family-wise rate). Its threshold is the 1 − α
  quantile of a generalised extreme-value distribution fitted by L-moments to the 43
  calibration-week maxima, far-out weeks capped (amendment 3); the empirical calibration alert rate is reported next to it.
- **Concept drift (labels):** daily log skill ratio log(MAE_model / MAE_seasonal-naive) and
  daily relative bias. Each is standardised with its calibration mean and standard deviation
  and tracked by a two-sided CUSUM with k = 0.5. The decision limit h gives an in-control
  average run length of 182 days, estimated by a 7-day moving-block bootstrap of the
  calibration series. Retrospectively, each period gets a change-point test: the maximum absolute
  cumulative sum of deviations from the period mean, against block permutations of the series.
- **Interval coverage:** weekly 80% coverage of the adopted Phase 4 interval method (if it is
  a residual method; otherwise `static`, stated in the output). Alert when the deviation leaves
  calibration mean ± z_{1−α/2} × the calibration-week standard deviation. That deviation
  includes the design effect of correlated errors, unlike a binomial band.
- **Slices (silent degradation):** weekly skill ratio per borough × horizon, volume segment ×
  horizon, hour period and near-holiday. One-sided normal p-values against each slice's
  calibration mean and standard deviation, Benjamini–Hochberg at q = 0.10 across slices per
  week. A slice flagged in a week when no aggregate family alerts is **silent degradation**.
- **Residual anomalies:** conformal p-values and zone-day BH at q = 0.05 (Phase 4 code). FDR
  control is the threshold's justification.
- **Data completeness:** weekly share of expected zone-hours present (zones active in the
  reference window), zones that went silent, empty citywide hours. **Validity:** weekly share
  of out-of-range values in the panel; monthly warehouse rejection rates. One-sided robust z
  against the calibration weeks (or 2023–2024 months for monthly rates), α = 1/26.
- **Deterministic gates (threshold 0 by requirement, not by choice):**
  - **Schema:** every bronze month 2023-01..2025-12, by Parquet metadata only. A required
    contract column missing or changing to an incompatible type fails; added or reordered
    columns are reported.
  - **Training–serving skew:** 2,000 random (origin, zone) pairs a month. Features are
    recomputed by an independent point-in-time implementation from the raw panel up to the
    origin and compared with the training frame. Any difference above float32 rounding
    fails.

## Validation experiments (choosing among methods)
On the 2025 weeks, synthetic problems are injected into a copy of the data, one at a time:
- **Unit change:** y-features × 1.1, × 1.25 and × 1.5.
- **Missingness:** 5% of values set to missing.
- **Zone outage:** 10% of zones reporting zero.
- **Stale feature:** `wait_p50_origin` frozen.
- **Model regression:** predictions × 1.15.

Measured at each method's calibrated threshold (matched false-alarm budget): detection rate
and detection delay. The primary drift statistic is the one with the highest mean detection
rate over injections. Ties within 0.05 go to PSI (the incumbent).

## Retraining recommendations
- **Rule:** recommend retraining when the skill-ratio CUSUM alarms, or coverage alerts in 2 of
  the last 3 weeks. Feature or prediction drift alone means "investigate", not "retrain":
  drift that does not hurt accuracy does not need a new model.
- **Backtest (2025):** a model fitted once on 2025-01-01 and never refitted, compared with:
  - the same model refitted at the first month start after each recommendation;
  - monthly refits.

  Paired 7-day block-bootstrap MAE ratios, and the number of refits.

## Champion–challenger and rollback
- **Registry:** an append-only JSON registry of model versions. Each version records its
  recipe, fit origin, training window, data fingerprint and metrics, with state shadow,
  champion or retired. Every promotion and rollback is an event with its evidence.
- **Promotion:** the challenger runs in shadow. It is promoted when the 95% block-bootstrap
  interval of the cumulative paired MAE ratio lies below 1 after at least 4 weeks. Weekly
  looks are corrected by Bonferroni over 52 possible looks, and every quality gate must pass.
- **Rollback:** the previous champion keeps running in shadow for 8 weeks after a promotion.
  Roll back if the new champion's CUSUM alarms in that period and the old champion's MAE over
  the alarm weeks is lower (paired interval below 1).
- **Replay:**
  - Champion: the incumbent fitted 2025-01-01.
  - Challenger: the Phase 1 winner fitted 2025-01-01, or, if the winner is the incumbent, the
    monthly-refitted incumbent.
  - Validation: a regression (challenger predictions × 1.3) injected two weeks after its
    promotion, to measure rollback delay. False rollbacks are counted without the injection.

## Quality gates (automated)
`phase6 --stage gates` evaluates, for the current state:
- **Data:** schema compatible, skew zero, completeness and validity within calibrated bounds.
- **Model:** challenger promotion test, no BH-flagged slice where the challenger is worse than
  the champion, interval coverage within the calibrated band.

It writes a pass/fail table with reasons, and exits non-zero on any failure, so CI can use it.

## Dashboard
A `GET /monitoring` route (provenance "evaluation") serves the Phase 6 outputs. The ML
Observability page gains a Phase 6 section: alert timeline by family, CUSUM chart, coverage
with its calibrated band, method comparison, slice alerts, data quality, schema, skew, gates
and registry events. The pilot reliability section stays.

## Holdout (ADR-0013 amendment 7)
Phase 6 sets every threshold on 2024 and adds no holdout choice. Replaying the monitor on 2026
is an extension after the single holdout is scored.

## Consequences
- 43 calibration weeks make the 1 − 1/26 threshold an extrapolation; simulations put the
  realised false-alert rate at 1.2–1.5× the budget (amendment 3), and the 2025 alert rates are the check.
- The calibration year is "normal" only in the sense of "what 2024 looked like": thresholds
  flag departures from 2024 variability, not from a true in-control state.

## Amendments from code review, before any Phase 6 result existed (2026-12-10)
1. **Scale floor and a separate missingness family.** A component that is almost always the
   same in 2024 (a missing share that is non-zero only in daylight-saving weeks) has a MAD of
   0; one past blip then became a z of millions and blinded its whole family (a probe: the
   feature-drift threshold rose to 2 million and a 6-sd drift went undetected in 34 of 34
   weeks). The scale is now the MAD, else the standard deviation, else the component's
   resolution (one row in the weekly sample for shares, 1 for counts, 0.1 on the log scale
   for validity rates). Missing shares form their own family, `feature_missingness`, so
   data-quality noise cannot set the drift threshold. Completeness uses counts (missing
   zone-hours, silent zones, empty hours).
2. **Gumbel fitted to quartiles, not moments.** One unusual 2024 week (a 15-sd holiday week in
   a probe) moved the moment-based threshold from 2.62 to 6.16; quartiles barely move.
   (Superseded by amendment 3: the quartile fit's "conservative" label was wrong.)
   Daylight-saving gap and overlap hours are not expected hours in completeness (they have
   no trips by construction). Promotion's weekly data gate covers completeness, validity of
   the week's month, schema and skew; interval coverage is not a promotion gate, because the
   static challenger has no intervals. A week without a gate result fails.
3. **GEV by L-moments with a far-out fence replaces the quartile Gumbel** (debugging,
   before any Phase 6 result). The earlier test checked one simulated calibration year.
   Averaged over 300 simulated 43-week calibrations, the quartile Gumbel gave 2.0–2.6% false
   alerts for light-tailed weekly maxima but 6.8% for heavy-tailed ones (t4), 1.76x the 3.85%
   budget: a Gumbel fixes the tail shape. The threshold is now the 1 − α quantile of a
   generalised extreme-value distribution fitted by L-moments (Hosking 1990; shape bounded to
   |k| ≤ 0.5), after capping calibration maxima beyond Tukey's far-out fence (Q3 + 3 IQR).
   Simulated: 4.4–4.7% (light), 5.1–5.2% (t4), 5.7% (log-normal) and 5.8% (t3) false
   alerts, i.e. 1.15–1.5x the budget (a shape fixed at the Gumbel value reaches 1.7x on the
   skewed and very heavy cases, so estimating the shape is kept);
   a single 15-sd calibration week raises the threshold by about 15% (78% without the fence,
   much more with moments). No fit from 43 weeks is both exactly calibrated and outlier-proof;
   the realised overshoot is stated, and each family reports how many calibration weeks it
   capped.

## Amendment after the results (2026-12-13, independent check)
4. **The "last window" gates read the wrong row.** Family files are saved in order of severity, and
   the completeness and validity gates took the final row. They reported the worst window, not the
   latest: validity showed November 2025 (fail) instead of December (pass). The gates now sort by
   date. Thresholds and alerts are unchanged.
