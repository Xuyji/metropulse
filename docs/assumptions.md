# Statistical assumptions and limitations

For each method: what it assumes, how the assumption was checked, and what is known to fail.
What the data itself cannot measure is in [data_limitations.md](data_limitations.md); the
formulas are in [math.md](math.md).

## Forecasting and model comparison

| Assumption | Check | Status |
|---|---|---|
| Features use only data available at the forecast origin | Code review of every lag; Phase 7 rebuilds features from panels truncated at quarterly cut points and compares them with the full-panel features (`metropulse pit`) | Holds: 12 cut points, 15 features, 19,617,696 forecast origins compared, 0 mismatches (`reports/generated/actual/extended/pit_validation.csv`) |
| Test periods are unseen by tuning and selection | Chronological folds; tuning on 2024, selection on 2025, 2026 locked behind a freeze (ADR-0021) | Holds |
| Days are the right resampling unit and 7-day blocks capture dependence | Block bootstrap over days; errors within a day are strongly correlated across zones and hours | Approximate. Phase 1 folds are 28 days, so each fold offers 4 blocks. With 14-day blocks or whole folds as clusters, the same two candidates pass (audit finding 10); few independent units remain either way |
| One comparison family per decision | Bonferroni across all candidates × slices (Phase 1: 33 comparisons) | Holds |
| 2025 performance carries over to later periods | The single 2026 scoring | Holds relative to the baseline (skill ratio 0.993 [0.919, 1.071]); raw WAPE rose from 11.1% to 11.8%, and January–February coverage fell to 72–75% |

**Limitations.** Phase 1's adopted model is 0.8% better than the incumbent on 2025 folds
(ratio 0.992, simultaneous interval 0.985–0.998): a real but small gain, and the 2025 folds also
chose it, so the estimate is optimistic. Low-volume zones are dominated by Poisson noise; no
model change reduced their error.

## Prediction intervals

| Assumption | Check | Status |
|---|---|---|
| Calibration scores are exchangeable with future scores | Calibration rows end at the month start; coverage tracked month by month | Approximate: demand shifts over time; the adaptive variant uses each new month |
| Coverage holds within slices, not just overall | Coverage by regime, horizon, segment, borough, near holiday | `regime` meets the rule overall and near holidays; coverage by zone varies (33% of zones are outside 75–85%) |
| The NB scale is a reasonable normaliser | Dispersion fitted per volume segment | Approximate; conformal coverage does not depend on it, only width does |

**Limitations.** Marginal coverage is guaranteed on average over rows, not for every zone. The
quantile-regression methods had slightly better scores but failed calibration and were not
adopted.

## Policy analysis (congestion pricing)

| Assumption | Check | Status |
|---|---|---|
| Parallel trends between treated and control zones | Event study, 2023 months against the 2024 baseline; joint wild bootstrap test | **Rejected** (p at the bootstrap floor); 2023 sits about 10% above 2024 |
| No anticipation | Drop the weeks between announcement and start | Holds |
| No effect at a fake start date | Placebo start in January 2024 | **Fails**: −9.3% |
| No effect in an untreated area | Placebo treatment of Downtown Brooklyn | **Fails** at 5% |
| No spillover into controls | Controls are outer-borough trips that never enter the zone | Partly: Manhattan north shows a spillover; controls exclude trips into the zone |
| Enough clusters for inference | 38 treated and 187 control zones, wild cluster bootstrap | Holds for the headline; placebos with 2–4 treated zones have unreliable bootstrap p-values |

The same three conditions fail in the 2026 extension (Downtown Brooklyn: −6.0%).

Because three of five conditions fail, the result is reported as a difference-in-differences
association, not a causal effect. The synthetic control, which models the earlier path, cannot
be told apart from placebo zones. Details: [policy_report.md](policy_report.md).

## Fleet simulation (SIMULATED)

| Assumption | Basis |
|---|---|
| Fleet size, costs and staging capacity | Chosen, not observed; varied in sensitivity runs |
| Demand equals recorded trips | A lower bound: unserved requests are not in the data |
| Vehicles move along observed OD flows at median trip times | From trips before each window |
| Drivers follow the plan | Not modelled: no behaviour, no surge pricing |

Results compare policies inside this model only. They are not estimates of NYC wait times,
costs or savings. See [optimization.md](optimization.md).

## Monitoring

| Assumption | Check | Status |
|---|---|---|
| 2024 weekly statistics represent normal variation | Thresholds fit on 2024; false-alert rate measured on 2025 and in 200 simulated calibrations | GEV with a fence: 4.4–5.8% simulated false alerts against the 3.85% (1/26) target, from light to heavy tails |
| Daily skill is stable enough for CUSUM | Run length set by block bootstrap; change-point permutation test | 3 alarms in each of 2024 and 2025 (7–8% of weeks, above budget); no significant 2025 change point |
| Calendar artifacts are not data faults | Validity rates by month | **Fails**: trip-duration mismatches spike at every daylight-saving change, so the validity gate alerts each March and November |

## Reproducibility

- Seeds are fixed; LightGBM runs in deterministic mode; DuckDB medians are exact, aggregates are
  ordered and bootstrap draws do not depend on row order (Phase 10 audit); the original study's re-run matched all 33 tables exactly.
- Results record commit, config hash, lock-file hash and data-manifest hash
  ([provenance.md](provenance.md)). Results produced before 2026-12-12 cannot show whether the
  code was uncommitted at the time.
