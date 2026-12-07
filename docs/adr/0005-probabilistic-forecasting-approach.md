# ADR-0005: Global quantile gradient boosting with conformal calibration, against statistical baselines

- Status: Accepted (to be revisited after Phase 3 baselines)
- Date: 2026-12-05

## Context
The target is hourly completed trips for ~263 zones, with strong daily and weekly seasonality and many low-volume zones. Decisions need intervals, not just point forecasts.

## Decision
- Baselines first: seasonal naive and statsmodels ETS/SARIMAX on aggregates.
- Main model: one global LightGBM model over all zones with quantile objectives, then split-conformal adjustment on a calibration window that precedes the test window.
- Report pinball loss, CRPS, and interval coverage, broken down by borough and hour, alongside point metrics.
- Track runs in MLflow (local file store).

## Consequences
One model to maintain instead of 263. Coverage guarantees from conformal assume exchangeability, which time series violate; coverage is therefore checked empirically per period, not assumed. If the global model fails to beat baselines significantly, that result is reported.
