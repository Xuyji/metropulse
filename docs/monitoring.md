# Monitoring, alerts and retraining triggers

> **Two monitors.** The Phase 6 platform (ADR-0018, `phase6.py`, `drift.py`, `data_quality.py`,
> `lifecycle.py`, `registry.py`) sets every threshold from 2024 variability and a false-alert
> budget; it is described in the next section. The pilot reliability monitor further down keeps
> its conventional thresholds as a historical benchmark.

## Phase 6 monitoring platform (extended profile)

Run in order: `metropulse --profile extended phase6 --stage monitor`, then `--stage lifecycle`,
`--stage gates` (exits 1 on any failed gate), `--stage report`. Outputs:
`reports/generated/actual/extended/phase6/`; the dashboard reads them through `GET /monitoring`.

| Signal | Statistic | Threshold |
|---|---|---|
| Feature drift | PSI, Jensen-Shannon, scaled Wasserstein, KS D per feature vs the model's training window; plus each feature's missing share | robust z per component on 2024 weeks; family = max z; 1 - 1/26 quantile of a GEV fitted by L-moments to the 2024 maxima (far-out weeks capped) |
| Prediction drift | same statistics per horizon vs the previous four weeks of predictions | as above |
| Concept drift | daily log(MAE model / MAE seasonal naive) and relative bias, two-sided CUSUM (k = 0.5) | h for a 182-day in-control run length, block bootstrap of 2024 |
| Interval coverage | weekly 80% coverage | 2024 mean ± z(1 - α/2) × 2024 week-to-week sd |
| Slices | weekly log skill per borough × horizon, segment × horizon, hour period, near holiday | one-sided p vs the slice's 2024 weeks, BH q = 0.10 per week; "silent" when no aggregate family alerted |
| Residual anomalies | conformal p-values, zone-day BH (Phase 4) | FDR q = 0.05 |
| Completeness | missing share of expected zone-hours, silent zones, empty city hours | family threshold as feature drift |
| Validity | monthly warehouse rejection and flag rates | family threshold on 2023-2024 months, monthly α |
| Schema | required contract columns and type families, every bronze month | any break fails (deterministic) |
| Training-serving skew | independent online recomputation of features vs the training frame | any mismatch beyond float32 rounding fails |

Why these thresholds: an operational budget of one false alert per 26 weeks per family, set on
the variability the data actually showed in 2024 (ADR-0018). With 43 calibration weeks the
realised false-alert rate is about 1.2–1.5x that budget in simulations (ADR-0018 amendment 3). Several features per family are
handled by the maximum statistic (family-wise control); slices by Benjamini-Hochberg.

**Retraining:** recommend when the skill CUSUM alarms or coverage alerts in 2 of 3 weeks; drift
alone means "investigate". **Promotion:** shadow challenger, cumulative paired MAE ratio upper
bound < 1 (Bonferroni over 52 weekly looks), every gate passing, no slice worse.
**Rollback:** within 8 weeks of a promotion, if the new champion's skill CUSUM alarms and the
previous champion (kept in shadow) was better since the promotion. Procedure:
`Registry.rollback(evidence)` restores the previous champion and records the evidence; a
rollback is itself an event and can be undone the same way.

## Pilot reliability monitor (historical benchmark)

Implemented in `src/metropulse/monitoring.py`; thresholds live in `configs/base.yaml`
(`monitoring:`). Windows are calendar weeks (Monday start) of the test period, evaluated as a
**historical replay**: TLC releases data months after the fact, so none of this is a live feed.

| Signal | Definition | Alert when | Why this value |
|---|---|---|---|
| Coverage | share of targets inside the calibrated 80% interval | \|observed − 0.80\| > 0.05 | a citywide week has ~88k zone-hour forecasts (binomial SE ≈ 0.0013), so a 5-point gap is far beyond sampling noise even with strong autocorrelation. For one zone-week (168 hours, SE ≈ 0.031) 5 points is only ~1.6 SE, so alerts are citywide, not per zone |
| Pinball degradation | weekly mean pinball of the uncalibrated quantiles ÷ the calibration-window value | ratio − 1 > 0.20 | a conventional default; to be revisited once several months of replay show normal week-to-week variation |
| Feature drift | PSI of each demand feature vs the training rows; worst feature per week | warn > 0.10, alert > 0.25 | the widely used PSI rule of thumb (0.1 small shift, 0.25 large shift); it is a convention, not derived from this data |
| Missing data | share of panel zone-hours with status `no_data` | > 1% | any whole-city empty hour is a data problem, not demand |
| Residual anomaly | (distance outside the calibrated interval) ÷ max(interval width, 1) | > 1.0 | a point more than one full interval width outside its interval |

Anomalies are counted per forecast: one zone-hour is scored once per horizon, so it can be
flagged twice. Reports give both counts (pilot: 5,843 flagged forecasts, 4,732 zone-hours).

Retraining trigger: the same alert kind (severity `alert`, never `warn`) in **2 consecutive
weekly windows**. One bad week (a holiday, a storm) should not retrain by itself; two in a row
suggests a persistent change. Anomalies never trigger retraining; they go to review.

These thresholds are documented defaults. The test suite checks the boundary behavior
(`tests/test_monitoring.py`), not that the values are optimal.
