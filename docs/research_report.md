# MetroPulse forecasting study: research report

**Provenance: actual results** on public NYC TLC HVFHV records, 2023-01..2025-12 (715,550,152
trips). Historical replay, not a live system. Every number below is copied from
`reports/generated/actual/study/research/` (generated tables, figures, model cards); design in
ADR-0008. Target = completed trips per taxi zone per hour (a lower bound on demand).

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

## Not done / limits
No advanced temporal or graph model (optional; needs zone adjacency). No MinT reconciliation.
One final period (a single realization). No weather or events. Completed trips understate demand.
