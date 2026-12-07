# ADR-0004: Chronological validation only

- Status: Accepted
- Date: 2026-12-05

## Context
Random splits on time series leak future information through autocorrelation, lagged features, and fitted statistics, and they inflate reported accuracy.

## Decision
- All evaluation uses rolling-origin backtests with fixed origins, explicit horizons, and an embargo gap at least as long as the longest lag window.
- Features for time *t* use only data with timestamps strictly before the forecast origin.
- Any fitted transform (scalers, target encodings, zone statistics, conformal calibration) is fit inside the training/calibration window only.
- The final test window (latest months) is touched once per reported model version.
- External covariates (holidays, weather) are admitted only if they would have been known at the forecast origin.

## Consequences
Lower but honest scores. The evaluation harness (Phase 3) enforces this with tests that fail when a feature row sees its own or later timestamps.
