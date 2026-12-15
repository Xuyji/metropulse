# ADR-0015: Phase 3 congestion pricing and ride-hail activity: pre-registered analysis plan

- Status: accepted (pre-registered 2026-12-09, before any post-policy outcome was computed)
- Builds on: ADR-0004 (temporal validation), ADR-0013 amendment 4 (the 2026 holdout)

## Question
How did the Manhattan congestion toll, which started 2025-01-05, change high-volume for-hire
(Uber/Lyft) activity? Outcomes: completed trips, where trips happen, wait to pickup, trip
duration and speed, and the split between Manhattan and the other boroughs.

## Verified policy facts (sources in the Phase 3 report)
- **Start:** 2025-01-05 00:00. The TLC data dictionary describes `cbd_congestion_fee` as a
  per-trip charge "starting Jan. 5, 2025".
- **Zone:** Manhattan local streets at or below 60th Street. Vehicles that stay on the FDR
  Drive, the West Side Highway/Route 9A or the Hugh L. Carey connections to West Street are
  not tolled.
- **Treatment geography:** MTA publishes the taxi zones that make a trip chargeable
  (data.ny.gov `yfdc-w5jh`, 38 zones, sha256 `8c1a5950…`). A trip is charged if it starts or
  ends in one of them.
- **Ride-hail charge:** $1.50 per charged trip on Uber and Lyft ($0.75 taxis), paid by the
  rider. It is the same at all hours. Private cars pay $9 at peak (weekdays 5–21 h, weekends
  9–21 h), 75% less overnight.
- **Charges already in place, unchanged:** the 2019 New York State congestion surcharge
  ($2.75 on ride-hail trips touching Manhattan below 96th Street) continues.
- **Timeline that could create anticipation:**
  - A $15 toll was due on 2024-06-30. It was paused in June 2024.
  - The revived $9 plan was announced 2024-11-14.
  - On 2025-02-19, USDOT wrote that it would rescind federal approval. The MTA sued and kept
    tolling, and federal courts later let the program continue.
- **Possible confounders in the same window:** five-day return-to-office orders. Amazon's
  took effect 2025-01-02, the federal order was signed 2025-01-20, and JPMorgan's took effect
  in March 2025. They push office travel up, mostly in the toll zone, at the same time.
  Lyft also credited the $1.50 back to riders during January 2025.

## Data and period
- **Trips:** TLC high-volume trip records, completed trips only. Unserved requests are
  invisible, so this analysis measures completed trips, not demand.
- **Period:** 2023-01-01 to 2025-12-31: 24 months before, 12 after. The 2026 records are
  the forecasting holdout. They are not read until the holdout is scored. A 2026 extension is
  then run with this same plan and reported separately.
- **Aggregates:** daily, by pickup zone × destination class. Destination classes: toll zone,
  Manhattan above 60th, other boroughs, airports (JFK 132, LaGuardia 138, Newark 1), unknown.
- **Validation of the geography:** in 2025 the share of trips with `cbd_congestion_fee > 0`
  is reported for each origin/destination class. Charged trips that neither start nor end in
  the zone are trips that passed through it, and they measure how contaminated the control
  group is.

## Groups
- **Treated flows:** trips that start or end in one of the 38 toll-zone taxi zones.
- **Control flows:** trips that start and end in the Bronx, Brooklyn, Queens or Staten
  Island, excluding the airports.
- **Spillover flows** (estimated separately, never used as control):
  - trips that touch Manhattan above 60th Street but not the toll zone;
  - airport trips.
- **Units for zone-level models:**
  - Treated units: the 38 toll-zone pickup zones, counting all their trips (all are charged).
  - Control units: other-borough pickup zones, counting only trips whose destination is also
    outside Manhattan and not an airport.

## Estimands
- Average effect on the treated flows of the policy *as a bundle*: rider charge, private-car
  toll, less traffic. The channels are not separately identified.
- **Primary outcome:** log daily completed trips.
- **Secondary outcomes:** median wait (request → pickup); median trip duration; mean speed
  (miles per hour of trip time) for trips that start and end in the toll zone vs trips that
  start and end in the other boroughs; each borough's share of all trips.

## Methods
1. **Difference in differences (primary).** At the zone-day level:
   y_zt = α_z + λ_t + γ_{g(z), week-of-year(t)} + β · Treated_z · Post_t + ε_zt.
   - The date effects λ_t absorb citywide shocks: weather, holidays, prices.
   - The group-by-week-of-year terms γ absorb seasonality that differs between the toll zone
     and the other boroughs (for example the December tourist peak in Midtown). They are
     identified from two pre-policy seasons and one post-policy season.
   - Estimation: alternating-projection demeaning, then ordinary least squares.
2. **Event study.**
   - The same model with monthly Treated × month indicators from 2023-01 to 2025-12;
     reference month 2024-12.
   - Parallel trends is tested jointly on the pre-period coefficients (Wald test).
   - Sensitivity to pre-trends uses the relative-magnitudes bound (Rambachan–Roth): a
     post-period violation may be up to M times the largest pre-period deviation. The
     breakdown value of M, where the interval first contains 0, is reported.
3. **Synthetic control.**
   - Treated unit: the toll-zone aggregate (weekly log trips).
   - Donors: the control pickup zones.
   - Weights: non-negative, summing to 1, fitted on 2023-01 to 2024-10, so the announcement
     window is not used for fitting.
   - Inference: each donor in turn is treated as a placebo. The p-value is the rank of the
     post/pre RMSPE ratio.
4. **Interrupted time series.**
   - Toll-zone weekly log trips: a segmented regression with a level change and a slope
     change at 2025-01-05, plus Fourier seasonality.
   - Uncertainty: Newey–West errors.
   - It has no control group, so it is descriptive unless no concurrent shock exists. The
     return-to-office orders mean that cannot be assumed.
5. **Doubly robust difference in differences** (Sant'Anna & Zhao, 2020, panel version).
   - Unit: zone. Outcome: change in mean log trips, same calendar months 2025 vs 2024.
   - Covariates: pre-period log volume, 2023→2024 growth, airport share, outbound share to
     Manhattan.
   - Overlap is checked first. If treated zones' propensity scores mostly exceed 0.95, or
     trimming removes more than half of the treated zones, the identifying assumption is not
     supported. The estimate is then shown only as a diagnostic, not a result.

## Uncertainty
- Errors clustered by zone (38 treated, about 190 control clusters).
- A wild cluster bootstrap (restricted, Rademacher, 9,999 draws) for every headline
  coefficient.
- Two-way clustering by zone and date as a robustness check, because daily shocks are common
  across zones.

## Assumption tests, placebos and robustness (all reported, whatever they show)
- **Anticipation:**
  - the event-study coefficients for 2024-06/07 and 2024-11/12;
  - the primary model re-estimated with 2024-11-14 to 2025-01-04 dropped.
- **Placebo date:** the same model on 2023-01..2024-12 with a fake start of 2024-01-07.
- **Placebo geography:** Downtown Brooklyn (taxi zones 33, 65, 66, 97), a business district
  outside the toll zone, treated as if tolled, against the remaining control zones.
- **Spillovers:**
  - the DiD for the spillover flows (Manhattan above 60th; airports) against the control
    flows;
  - controls re-estimated without the zones across the river from the toll zone (Long Island
    City, DUMBO, Williamsburg, Downtown Brooklyn: 7, 33, 34, 65, 66, 80, 97, 112, 145, 146,
    179, 193, 223, 226, 255, 256, 260).
- **Return-to-office confounding:**
  - the DiD separately for weekends (office mandates matter little) and weekdays;
  - separately for overnight hours 0–5 (the rider charge applies, the car toll is
    discounted, commuting is minimal).
  - These narrow the confounding; they do not remove it.
- **Robustness:**
  - outcome in levels instead of logs;
  - January dropped (Lyft's credit, weather);
  - leave-one-borough-out controls;
  - weekly instead of daily aggregation.

## Language rule
A result is called **causal** only if three conditions hold:
- the pre-period test does not reject parallel trends at 5%;
- the anticipation and placebo checks are clean;
- the weekend-only estimate agrees in sign with the primary one.

Otherwise it is reported as a **difference-in-differences association**, with the failed
condition named. Descriptive before/after changes are always labelled descriptive.

## Amendments made on synthetic data, before any real outcome was computed (2026-12-09)
1. **Event study is year over year.** With one treated-by-month indicator for every month, the
   indicators absorb the group-specific seasonality that the week-of-year terms are meant to
   remove. The two are only weakly separated, by the reference month alone. On synthetic data
   with a flat true trend, every pre-period coefficient traced the seasonal cycle (up to 0.033).
   The event study therefore uses:
   - group-by-month-of-year seasonal effects, estimated from all three years;
   - treated-by-month indicators for 2023 and 2025 only, with 2024 as the baseline year.

   A 2025 coefficient is the change relative to the same month of 2024. A 2023 coefficient is a
   placebo: did the groups differ between 2023 and 2024 with no policy? The twelve 2023
   coefficients are the parallel-trends test. The announcement window (Nov–Dec 2024) sits in the
   baseline year; it is examined by the dropped-window robustness check. The primary DiD keeps
   group-by-week-of-year effects: with a single post indicator it is not affected.
2. **The parallel-trends test of record is a wild cluster bootstrap.** Restricted, Rademacher,
   9,999 draws. On 20 synthetic datasets with no pre-trend (60 zone clusters, 12 restrictions),
   the analytic cluster-robust F test rejected 45% of the time at the 5% level. The bootstrap
   rejected 5%. The analytic F is still reported, labelled as known to over-reject. The language
   rule's "does not reject parallel trends" refers to the bootstrap test.
3. **Collinearity is an error.** A regressor that the fixed effects absorb makes the estimator
   stop with an error rather than return an arbitrary least-squares solution.
4. **Sample rules for log outcomes.** Fixed before any real outcome was computed.
   - A zone enters the panel only if its unit averaged at least 20 trips a day before the
     announcement (2024-11-14). Zones near zero make log changes noise.
   - Zone-days with zero trips are dropped from log models; their count is reported. The
     levels model keeps every day.
   - Overnight model (0–5 h): at least 5 trips a night.
   - Speed: zone-days with at least one hour of within-group driving.
   - Synthetic control fitting window: 2023-01 to 2024-10. Post window: from 2025-01-05. The
     announcement weeks are in neither.
5. **Placebo date ends before the announcement.** The placebo with a fake start on 2024-01-07
   uses data up to 2024-11-13. Its "post" period would otherwise contain the weeks after the real
   $9 toll was announced. Any anticipation would then show up as a failed placebo.
6. **Inference details fixed in review.**
   - Every wild-bootstrap draw is re-residualised on all fixed effects. Flipping signs by zone
     otherwise leaves date and seasonal components in the bootstrap residuals.
   - The volume-weighted check uses weighted means when absorbing fixed effects.
   - Synthetic control keeps only weeks in which every toll-zone zone is complete, and reports
     how many weeks that drops.
   With draws re-residualised, the 20-dataset size check was repeated: the bootstrap rejected 5%
   of flat datasets and the analytic F test 45%, as before. Amendment 2 stands.
7. **Synthetic-control solver: NNLS instead of SLSQP** (2026-12-11). The first full run stopped
   when SLSQP hit its iteration limit while fitting synthetic-control weights on the real panel.
   The weights are now found by non-negative least squares with a heavily weighted sum-to-one
   row, a standard reformulation of the same simplex-constrained least squares. Same estimator,
   same optimum: on a simulated 95-week × 150-donor case both solvers reached identical residual
   sums; the synthetic-control tests pass unchanged. Disclosure: the primary
   difference-in-differences estimate had already been computed (it is logged) when this
   change was made; no synthetic-control, placebo or robustness result had been computed. The
   change is numerical and does not depend on any result.
8. **Synthetic control on the mean per toll-zone zone** (2026-12-11, **after** seeing results).
   As registered, the treated series was the weekly *sum* over the 38 toll-zone zones (log ≈ 14)
   while the donors were single zones. No weighted average of single zones reaches that level,
   so the fit put all weight on one donor and left a constant gap of ~3.1 log units (reported as
   "+2,075%"); its pre-period RMSPE (3.16 log units) shows the fit failed. Synthetic control has
   no intercept, so the constant log(38) offset of a sum versus a mean breaks it. The analysed
   series is now the *mean* per toll-zone zone. This correction was made after the results were
   seen; both versions are kept in `phase3_results.json` (`synthetic_control` and
   `synthetic_control_as_registered`, the latter labelled not interpretable), and the report
   says so. It does not affect the difference-in-differences estimates, the checks or the
   causal-language verdict, which do not use the synthetic control.
9. **Exact daily medians** (2026-12-12, Phase 10 audit, after the results). The daily median
   wait and trip duration per pickup zone used DuckDB's `approx_quantile`, whose result depends
   on the thread count: on 2025-03 data, 1 thread and 12 threads gave different medians for 36%
   of zone-days (at most 0.7% apart). The results therefore could not be reproduced on another
   machine. They now use the exact `quantile_cont`, and each month's cached aggregate is keyed on
   its SQL and source file, so the change is picked up. This is a reproducibility fix, not an
   analytic choice; Phase 3 is rerun with it, and any change in the secondary outcomes is
   reported.
10. **Bootstrap draws no longer depend on row order** (2026-12-12, Phase 10 audit, after the
    results). Rerunning amendment 9 left every coefficient unchanged to 1e-14, but moved two
    wild-bootstrap p-values: the Downtown Brooklyn placebo from 0.036 to 0.045, airports from
    0.169 to 0.179. Cluster codes followed row order, and DuckDB's GROUP BY returns rows in no
    fixed order, so the same seeded sign flips landed on different clusters. With 999 draws the
    Monte Carlo error of a p-value near 0.04 is about ±0.006, which explains the size of the
    move. Clusters are now coded in sorted order and the aggregates are written in a fixed
    order, so a rerun reproduces every p-value. Neither p-value crosses 0.05, so the verdict
    (placebo geography not clean; label "difference-in-differences association") is unchanged.
    The rerun with the fix (commit `ffe542e`, code clean) gives 0.046 for the Brooklyn placebo
    and 0.190 for airports; every coefficient is unchanged.
11. **Year-over-year dates** (2026-12-13, independent check, after the results). The descriptive
    "same dates" comparison kept 29 February 2024, so 2024 had one day more than 2025. The day is
    now excluded. The difference-in-differences estimates do not use this table.
12. **Registered but not reported:** separate June and July 2024 anticipation coefficients.
    Amendment 1 made 2024 the event-study baseline and covers only November and December.
13. **The 2026 extension: choices the longer period needs** (2026-12-13, after the forecasting
    holdout was scored and before any 2026 Phase 3 aggregate or estimate existed).
    - **What was already known.** The Phase 9 results: citywide demand in each 2026 month was 2.6%
      to 8.0% above the same month of 2025, and forecast error by zone group. No comparison of
      toll-zone and control trips in 2026 had been made. The 2025 results were known.
    - **Period:** 2023-01-01 to 2026-10-31. Units, groups, outcomes, eligibility (fixed on
      pre-announcement data), methods, checks, draws, seed and language rule do not change.
    - **Event study:** indicators for 2023, 2025 and 2026; 2024 stays the baseline. The
      parallel-trends test is still the twelve 2023 months.
    - **Same-dates comparisons** (doubly robust DiD, year-over-year table, toll-zone share): 2026
      against 2024, 5 January to 31 October in every year.
    - **Synthetic control and interrupted time series:** same fitting window; the post-period
      runs to the last complete week of October 2026.
    - **One added quantity, descriptive:** the mean event-study coefficient for January to October
      2026 minus the same mean for 2025, clustered by zone. Below zero means the gap kept widening;
      near zero means it held. It cannot say whether the charge caused the gap, and it does not
      enter the language rule.
    - **MTA speeds:** the saved file ends in August 2025, so there is no 2026 speed cross-check.
    - **Reporting:** separate folder (`phase3_2026`), separate report. The 2025 results are not
      replaced. The placebo-date check uses only data before the announcement, so it must
      reproduce the 2025 study's value; this is checked.
