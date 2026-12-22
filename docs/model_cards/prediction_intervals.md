# Model card: prediction intervals and anomaly flags (`regime` conformal)

## Summary

Turns each point forecast of the demand forecaster
([demand_forecaster.md](demand_forecaster.md)) into 50%, 80% and 95% intervals, and flags
zone-hours whose observed demand is unusually far from the forecast. Adopted in Phase 4
(ADR-0016) from eight interval methods.

| | |
|---|---|
| Method | Normalised split conformal, Mondrian by regime × horizon ([math.md](math.md) §2) |
| Regimes (known at the origin) | holiday (near a federal holiday or observance), severe forecast (day-2 forecast ≥ 2.5 mm rain or any snow), normal |
| Calibration | The forecaster's own out-of-sample residuals, using only targets observed before each month starts |
| Anomaly flag | Conformal tail p-value < 0.01 |
| Code | `probabilistic.regime`, `phase4.holdout_intervals`, `phase4_analysis.run_anomaly` |

## Selection rule (pre-registered)

The interval score's simultaneous interval against the static method lies below 1; 80% coverage
within 2 points of nominal overall and near holidays; no regime more than 5 points worse than
static. `regime` was the only method that passed. Quantile regression (`qr`, `cqr`) scored
slightly better but failed calibration; adaptive conformal (`aci`) was worse than static.

## Evaluation (2025, monthly refits; development data)

6,910,062 zone-hour forecasts.

| Slice | 80% coverage `regime` | 80% coverage static | Mean 80% width `regime` |
|---|---|---|---|
| All | 80.3% | 80.2% | 37.7 trips |
| Near holidays | 79.2% | 72.6% | 45.2 |
| Severe forecast | 80.1% | 74.1% | 46.4 |
| Horizon 1 h / 24 h | 80.4% / 80.3% | 80.3% / 80.1% | 35.3 / 38.8 |
| Zones under 1 trip/h | 98.1% | 85.0% | 1.2 |
| Zones 1–10 trips/h | 78.2% | 79.7% | 5.4 |

- Weighted interval score 0.908× static (simultaneous interval 0.905–0.912).
- **Where it falls short:** 33% of zones have 80% coverage outside 75–85%; the method calibrates
  regimes and horizons, not individual zones. Zones under 1 trip per hour are over-covered,
  because their counts are mostly 0 or 1.
- **Do not use the 80% interval as stated in these zones.** It covered 52.9% of 2025 outcomes at LaGuardia, 54.5% in
  Flushing Meadows-Corona Park, 59.5% in Brooklyn Navy Yard and 59.5% at JFK. Every zone is in
  [zone_coverage.csv](../../reports/generated/actual/extended/phase4/zone_coverage.csv).

**Anomaly flags** (p < 0.01): 0.65% of ordinary zone-hours flagged against a nominal 1%, and
1.9–4.3% in stress periods, near holidays, on unusual demand days and in severe weather. A rule flagging
residuals more than 3 median absolute deviations from the forecast flags 9.0% of ordinary hours.
Detection of planted anomalies is in the Phase 4 report (SIMULATED injections).

## Unseen evaluation

Scored once on 2026, both as pre-registered (calibration grows with each observed 2026 month)
and with calibration frozen at 2025 (Phase 9):

| Calibration | 50% | 80% | 95% | 80% width |
|---|---|---|---|---|
| Grows with each observed month | 49.6% | 79.4% | 94.4% | 39.4 trips |
| Frozen at 2025 | 49.0% | 78.7% | 93.9% | 38.1 trips |

The 80% coverage is consistent with its target over the period (95% interval 77.9–80.7%), but was
72.4% in January and 75.2% in February.

## Limitations

- Coverage is marginal: guaranteed on average across rows that resemble the calibration data,
  not for every zone or every day.
- A shift in demand after calibration (a new policy, an outage) widens or narrows true coverage
  until the next month's residuals arrive.
- The flags are statistical surprises, not confirmed incidents.
