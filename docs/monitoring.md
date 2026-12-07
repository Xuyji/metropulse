# Monitoring, alerts and retraining triggers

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
