# ADR-0021: Phase 9 out-of-time validation on 2026

- Status: accepted (pre-registered 2026-12-12, before any 2026 forecast, target summary,
  interval or simulation existed)
- Builds on: ADR-0013 (the single 2026 holdout and its amendments 4–7), ADR-0016 (intervals),
  ADR-0017 (allocation policies), ADR-0018 (monitoring), ADR-0019 (point-in-time validation)

## Context
TLC has published January to October 2026 (checked 2026-12-12: October's file is 546,920,216
bytes, the same as the local copy; November and December return 403). These ten months were
reserved by ADR-0013 as the unseen evaluation period, scored once after every development choice
is frozen. ADR-0013 fixes what the holdout scores for the point model (the Phase 1 winner on its
adopted cadence, the incumbent, seasonal naive, the 4-week median) and amendments 5–7 add the
Phase 4 intervals and the Phase 5 and 6 extensions. This ADR adds the rest of the out-of-time
study: a written freeze, a like-for-like comparison with 2025, shift measurement, a frozen versus
adaptive comparison for intervals as well as point forecasts, a degradation analysis and the
2026 policy replay. All of it reads the same single scoring of 2026.

**What about 2026 has already been computed.** The `extended` warehouse build ingested the 2026
files and its run record holds per-month input, accepted and rejected row counts. Those counts
were not used for any choice. No 2026 forecast, error, demand summary, interval, monitor statistic
or simulation exists. External covariates (weather, transit, congestion charges, airports)
extend into 2026; Phase 2 adopted none of them.

## Decision

**Periods.**

| Period | Use |
|---|---|
| 2023-01 to 2025-12 | Development: training, tuning (2024 folds), model selection, cadence choice, interval method choice and policy choice (2025) |
| 2025 evaluation months | Calibration: the frozen recipe's own out-of-sample predictions, on the adopted cadence, give the interval residuals (ADR-0016 amendments 6–7) |
| 2026-01-01 to 2026-10-31 | Final evaluation: scored once |

**Freeze (`phase9 --stage freeze`, development data only).** Refuses unless the tree is clean
and the Phase 1, 2, 4, 5 and 6 decisions exist. It writes `phase9/frozen.json` with the commit,
the config hash, and the SHA-256 of every decision file (Phase 1 selection and cadence, tuned
parameters, Phase 2 decision, Phase 4 decision, Phase 5 decision, Phase 6 thresholds). It fits
the frozen static model (the Phase 1 recipe with Phase 2 columns, trained through 2025-12-31)
and saves it with its hash. It also computes the 2025 reference predictions described below.
The holdout refuses to run if any hash differs, and uses the saved static model rather than a
refit.

**Historical reference.** The same recipe, trained at 2025-01-01 and scored on 2025-01 to
2025-10 statically and on the adopted cadence: the same months, the same model age and the same
retraining schedule one year earlier. Development data only.

**Confirmatory questions** (Holm across the four at family-wise 5%; every bootstrap uses 7-day
blocks of days, 9,999 draws, seeded from config):

1. **Degradation against history.** Skill S = MAE of the frozen static model / MAE of seasonal
   naive, January to October. Statistic: S(2026) / S(2025), each year bootstrapped
   independently. A ratio whose interval lies above 1 means the model lost skill relative to a
   baseline that faces the same 2026 demand.
2. **Adaptive versus frozen point model.** MAE of the adopted cadence / MAE of the frozen static
   model on 2026 (ADR-0013's comparison).
3. **Interval calibration.** Empirical coverage of the adopted method's central 80% interval on
   2026, with its interval. Calibrated means the interval contains 0.80.
4. **Policy effectiveness.** In the 2026 simulation, paired total cost of the Phase 5 adopted
   policy minus `static_historical` (no forecast), with ADR-0017's cluster bootstrap over
   window-weeks. Still effective means the interval lies below zero.

**Reported without a confirmatory test** (bootstrap intervals, no adoption follows from them):
- WAPE and MAE by month, horizon, volume segment and borough for every model, 2026 next to the
  2025 reference.
- **Model age:** static / adaptive MAE ratio by month since training, 2026 next to 2025.
- Quarterly and error-triggered retraining against static (ADR-0013 trigger rule).
- **Intervals, frozen versus adaptive calibration:** the adopted method with calibration
  residuals from 2025 only, against the pre-registered version that also uses 2026 months
  already observed. Coverage at 50/80/95%, width, weighted interval score, by month, horizon and
  segment.
- **Temporal shift:**
  - PSI of the model's features by month against the frozen model's training window (as in the
    Phase 1 drift stage).
  - Target shift: Wasserstein distance and KS statistic of zone-hour demand, each 2026 month
    against the same month of 2025.
  - The Phase 6 monitor replayed on 2026 with its frozen 2024 thresholds: alarms per family and
    week, change points.
- **Degradation analysis:** error growth from 2025 to 2026 decomposed by borough, volume
  segment, horizon, hour of day and the congestion zone. The correlation between monthly error
  ratios and monthly PSI is shown, but with ten months it is descriptive only.

**Policy replay (simulation, labelled as such).** Five windows at the 2025 windows' calendar
positions, all Mondays without DST days: 2026-01-05, 02-09, 04-06, 07-06 and 10-05, 14 days
each. OD flows and travel times come from 2025-10 to 2025-12, before every window. Policies:
`static_historical`, `seasonal_naive`, `median_4wk`, `lgb_point` (frozen static forecasts), the
Phase 5 adopted policy if it differs, and `oracle_hindsight`. Scenario policies use the holdout
intervals. Multi-period policies run only if one was adopted.

**Rules.**
- One scoring. `holdout_started.json` is written before any 2026 value is read, and every stage
  refuses to re-run once it exists. If a stage crashes after that, the crash, its cause and the
  rerun are recorded in `phase9/incidents.json` and the report.
- No choice is changed after 2026 is seen. Fixes needed to make code run on 2026 (a missing zone,
  a date edge) are recorded as incidents and may not change a model, a threshold or a metric.
- Every result is reported, including degradation and analyses that fail or are inconclusive.
  The report has a section for unsuccessful and inconclusive analyses.
- Anything decided after 2026 is seen is labelled exploratory.

## Consequences
- Ten months of one year are one realization: a degradation or an improvement may be luck, and
  the comparison with 2025 has one year on each side.
- The 2025 reference uses the same recipe, which was selected on 2025. It is not an unseen
  benchmark. Its role is to show the same model, at the same age, one year earlier.
- Seasonal naive also changes in 2026, so a change in skill S mixes model degradation with any
  change in how predictable demand is week to week. Both WAPEs are reported next to S.
- The policy replay is a simulation from the frozen forecasts. It shows whether the forecasts
  still help the simulated fleet model, not what would happen to a real fleet.

## Amendment made while building, before any 2026 value existed (2026-12-12)
1. **Details the policy replay needed.**
   - **Q4 when the no-forecast policy was adopted.** Phase 5's rule can adopt
     `static_historical` itself (it did in a synthetic test). Q4 would then compare a policy
     with itself. In that case Q4 tests `lgb_point` against `static_historical`: do the frozen
     forecasts still beat planning without them?
   - **Which point forecast the planners see.** `lgb_point` uses the point forecast the holdout
     intervals are built around, which is the adopted cadence's forecast. That is what a
     deployment would run. The frozen static model's forecasts are compared in the accuracy
     section.
   - **Calibration weeks of the January window.** The scenario policies calibrate on the four
     weeks before each window. For the January window those weeks are in December 2025, so
     they use Phase 4's development predictions; every later window calibrates on 2026 weeks
     already observed.
   - **Months are paired by position.** The 2025 reference and 2026 are compared month by month
     by position in the period (month 1 = January in both years), not by calendar month.
2. **Code review fixes, before any 2026 value existed (2026-12-12).**
   - **The freeze covers the code.** It records the git tree hash of `src/`. The holdout refuses
     if that hash changed or `src/` has uncommitted edits. HEAD itself may move, because the
     freeze's own outputs are committed afterwards.
   - **The monitor replay ends on Monday 2026-10-19**, the last week with seven days of targets;
     the week of 10-26 has six.

## Amendment while the holdout was running, before any 2026 result was seen (2026-12-13)
3. **Q4's p-value is recomputed with the corrected sign-flip test.** The frozen `paired` samples
   sign flips with an absolute tolerance and can report a p below 2/2^G, the smallest the test can
   give (about 0.002 for ten clusters). After the frozen stages finish, Q4 and the Holm adjustment
   are recomputed from the saved daily results with the corrected test (ADR-0017 amendment 5).
   Both versions are reported and the rerun is recorded as an incident. The corrected one is used
   for the conclusion, whichever direction it moves. Cost differences, intervals, models and
   thresholds do not change.
4. **First-day overlap, disclosed and not changed.** A refit trains on targets up to the midnight
   that starts its first test day, but forecasts for that day can be issued up to 24 hours before
   midnight. About 1.5% of test rows therefore come from a model that saw up to a day of later
   targets. On the 2025 selection folds, dropping those rows leaves the `lgb_flow` ratio at 0.992.
   Monthly refits have more such rows than a static model, so Q2 carries a small bias towards the
   refitted one.
5. **What 2025 predicts for Q2, noted in advance.** In 2025 monthly refitting beat the static model
   by 0.9%, but by 0.2% without December. The 2026 period has no December.
