# Congestion pricing and ride-hail activity in New York City: extension to 2026-10

*MetroPulse Phase 3 policy analysis. Pre-registered plan: [ADR-0015](../../../../../docs/adr/0015-phase3-congestion-pricing-causal-protocol.md). Generated from `phase3_results.json` (commit `c080cea`).*

**This is the pre-registered 2026 extension, reported separately from the 2025 study ([phase3_report.md](../phase3/phase3_report.md)).** Same plan, ten more months; the choices the longer period needed were fixed before any 2026 estimate (ADR-0015 amendment 13). The 2025 results are unchanged.

## Summary

- **Status of the headline estimate: difference-in-differences association.** Conditions not met: `parallel_trends_not_rejected`, `placebo_date_clean`, `placebo_geography_clean`.
- **Completed trips picked up in the toll zone**, relative to trips within the outer boroughs, after seasonal adjustment: -18.7% (95% CI -20.1% to -17.4%); wild cluster bootstrap p = < 0.001; 38 toll-zone and 187 control zones.
- **Did the gap persist?** Mean gap to the same months of 2024 (January to October): 2023 +10.2% (95% CI +8.4% to +11.9%); 2025 -9.7% (95% CI -10.7% to -8.7%); 2026 -20.1% (95% CI -21.4% to -18.8%). Change from 2025 to 2026: -11.5% (95% CI -12.5% to -10.6%).
- **Parallel trends (2023 vs 2024 placebo months):** wild bootstrap joint p = < 0.001; largest placebo month 12.9%. Breakdown value M = 1.57 (post-period trend violation, as a multiple of the largest pre-period one, that would make the interval include 0).
- **Synthetic control:** mean post-period gap -12.4%; placebo p = 0.144 across 186 donor zones (treated series: mean weekly trips per toll-zone zone (ADR-0015 amendment 8)).
  As registered, the treated series was the sum over toll-zone zones; its pre-period fit failed (pre-fit RMSPE 3.16 log units), so the mean per zone is used instead (ADR-0015 amendment 8, a correction made after seeing results).
- **Wait to pickup:** -6.7% (95% CI -7.3% to -6.1%). **Trip duration:** +4.1% (95% CI +3.4% to +4.7%). **Speed of trips inside each group:** +0.4% (95% CI +0.0% to +0.8%).
- Completed trips only: unserved requests are not in the data, so this is not a measure of demand.

## 1. The policy

| Fact | Detail |
|---|---|
| Start | 5 January 2025, 00:00 ([TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)) |
| Zone | Manhattan local streets at or below 60th St; FDR Drive, West Side Highway / Route 9A and Hugh L. Carey connections excluded ([MTA](https://www.mta.info/fares-tolls/tolls/congestion-relief-zone/about)) |
| Ride-hail charge | $1.50 per trip starting or ending in the zone (Uber, Lyft), any hour; $0.75 taxis ([MTA](https://www.mta.info/fares-tolls/tolls/congestion-relief-zone/taxi-fhv-tolls)) |
| Car toll | $9 peak (weekdays 5-21 h, weekends 9-21 h), 75% less overnight |
| Unchanged | NY State congestion surcharge since 2019: $2.75 per ride-hail trip touching Manhattan below 96th St ([TLC](https://www.nyc.gov/site/tlc/about/congestion-surcharge.page)) |
| Anticipation | $15 plan due 30 Jun 2024, paused in June 2024; $9 plan announced 14 Nov 2024 ([NY1](https://ny1.com/nyc/all-boroughs/news/2024/11/14/congestion-pricing-to-resume-with-lower-tolls--hochul-announces)) |
| Legal challenge | USDOT moved to rescind approval on 19 Feb 2025; the MTA sued and kept tolling; federal courts let the program continue ([NY1](https://ny1.com/nyc/all-boroughs/news/2025/02/19/trump-administration-pulls-approval-for-congestion-pricing)) |
| Coincident shocks | Five-day return-to-office orders: Amazon from 2 Jan 2025, federal staff from 20 Jan 2025, JPMorgan from March 2025 ([NPR](https://www.npr.org/2025/01/02/nx-s1-5237654/amazons-return-to-office-policy-takes-effect-thursday)); Lyft credited the $1.50 back during January 2025 |

## 2. Data and treatment geography

Completed Uber and Lyft trips from the TLC High Volume FHV records, 2023-01-01 to 2026-10-31 (314,998 zone-days in the main panel). The 2026 records were read only after the forecasting holdout had been scored. The toll zone is the MTA's list of 38 taxi zones ([data.ny.gov yfdc-w5jh](https://data.ny.gov/d/yfdc-w5jh)).

**Does the geography match who was charged?** Share of 2026 trips carrying the charge, by pickup and drop-off class (charged trips that neither start nor end in the zone passed through it):

| Pickup class | Drop-off class | Trips | Charged share |
|---|---|---|---|
| airport | airport | 160,931 | 3.6% |
| airport | cbd | 2,529,022 | 96.0% |
| airport | manhattan_north | 794,184 | 13.3% |
| airport | other | 1,271,007 | 8.4% |
| airport | outer | 2,879,854 | 0.2% |
| cbd | airport | 4,097,875 | 99.7% |
| cbd | cbd | 28,094,979 | 99.6% |
| cbd | manhattan_north | 5,526,110 | 98.5% |
| cbd | other | 3,411,376 | 99.2% |
| cbd | outer | 8,765,953 | 98.9% |
| manhattan_north | airport | 1,331,781 | 30.4% |
| manhattan_north | cbd | 5,380,244 | 98.2% |
| manhattan_north | manhattan_north | 11,522,072 | 5.3% |
| manhattan_north | other | 992,288 | 29.6% |
| manhattan_north | outer | 5,714,495 | 17.5% |
| other | airport | 365 | 1.6% |
| other | cbd | 287 | 97.9% |
| other | manhattan_north | 271 | 8.1% |
| other | other | 3,668 | 0.6% |
| other | outer | 6,972 | 0.1% |
| outer | airport | 4,370,007 | 4.2% |
| outer | cbd | 7,485,511 | 98.7% |
| outer | manhattan_north | 5,752,373 | 11.3% |
| outer | other | 3,924,649 | 9.7% |
| outer | outer | 107,869,688 | 0.1% |

## 3. Methodology

Units are pickup zones $z$ and days $t$. Treated units are the toll-zone pickup zones (all their trips are charged). Control units are outer-borough pickup zones, counting only trips that also end in the outer boroughs away from the airports, which are never charged unless they pass through the zone. $y_{zt}$ is the log of completed trips.

**Difference in differences (primary).**

$$y_{zt} = \alpha_z + \lambda_t + \gamma_{g(z),\,w(t)} + \beta\, D_z \mathbb{1}[t \ge \text{5 Jan 2025}] + \varepsilon_{zt}$$

$\alpha_z$ zone effects; $\lambda_t$ date effects (weather, holidays, citywide prices); $\gamma_{g,w}$ separate week-of-year seasonality for the treated and control groups, identified from two pre-policy seasons. $\beta$ is the average change in log trips for treated zones relative to the counterfactual implied by the controls; $e^{\beta}-1$ is reported. Fixed effects are absorbed by alternating projections.

**Event study (year over year).** Seasonality enters as group $\times$ month-of-year effects, and $D_z \times \text{month}$ indicators exist for 2023, 2025 and 2026, so 2024 is the baseline year:

$$y_{zt} = \alpha_z + \lambda_t + \gamma_{g(z),\,m(t)} + \sum_{k \notin 2024} \delta_k\, D_z \mathbb{1}[t \in k] + \varepsilon_{zt}$$

$\delta_k$ for a month from 2025 on is the policy-period change relative to the same month of 2024; $\delta_k$ for a 2023 month is a placebo, and $H_0: \delta_{2023\text{-}01} = \dots = \delta_{2023\text{-}12} = 0$ is the parallel-trends test. A version with an indicator for every month was rejected before any real data were used: on synthetic data it absorbed the seasonality (ADR-0015, amendment 1).

**Inference.** Errors are clustered by zone (CR1). Every headline p-value is a restricted wild cluster bootstrap (Rademacher weights, 9,999 draws, null imposed). The joint pre-trend test is also bootstrapped: on synthetic data with no pre-trend, the analytic cluster-robust F test rejected 45% of the time at the 5% level, the bootstrap 5% (ADR-0015, amendment 2). Two-way clustering by zone and date is reported as a check.

**Sensitivity to pre-trends** (relative magnitudes, after Rambachan and Roth 2023): allowing the post-period violation of parallel trends to be up to $M$ times the largest placebo-month deviation, the breakdown value is $M^* = (|\hat\beta| - 1.96\,\widehat{se}) / \max_k |\hat\delta_k^{2023}|$.

**Synthetic control** (Abadie, Diamond and Hainmueller 2010). Weights $w \ge 0$, $\sum w_j = 1$ minimise $\sum_{t \in \text{pre}} (Y_{1t} - \sum_j w_j Y_{jt})^2$ over weekly log trips, fitted on 2023-01 to 2024-10. Inference: each control zone in turn is treated as if tolled; the p-value is the rank of the toll zone's post/pre RMSPE ratio among all units.

**Interrupted time series.** Weekly toll-zone log trips on a trend, a level change and a slope change at 5 January 2025, and three annual Fourier pairs, with Newey-West errors. It has no control group, so it is descriptive unless nothing else changed that week.

**Doubly robust DiD** (Sant'Anna and Zhao 2020). With $\Delta Y_z$ the change in mean log trips (2026 vs 2024, same dates), propensity $p(X)$ and outcome model $m_0(X)$ fitted on controls,

$$\hat\tau = \frac{1}{n}\sum_z \Big[\frac{D_z}{\bar D} - \frac{p(X_z)(1-D_z) / (1-p(X_z))}{\overline{p(1-D)/(1-p)}}\Big]\,\big(\Delta Y_z - m_0(X_z)\big).$$

Covariates: 2023 log volume, 2023-24 growth, airport share and Manhattan-bound share of trips. Overlap is checked first; the estimate is shown as a result only if it holds.

## 4. Results

### Descriptive changes (no control group)

![Weekly trends](figures/weekly_trends.png)

Change in completed trips, 5 Jan - 31 Oct 2026 vs the same dates of 2024 (29 February excluded):

| Trip touches toll zone | Pickup class | 2024 | 2026 | Change |
|---|---|---|---|---|
| no | airport | 5,072,874 | 5,037,413 | -0.7% |
| no | manhattan_north | 18,228,809 | 19,328,693 | +6.0% |
| no | other | 7,617 | 11,156 | +46.5% |
| no | outer | 104,143,165 | 120,383,068 | +15.6% |
| yes | airport | 2,413,473 | 2,501,687 | +3.7% |
| yes | cbd | 51,806,719 | 49,359,172 | -4.7% |
| yes | manhattan_north | 6,212,754 | 5,324,807 | -14.3% |
| yes | other | 148 | 284 | +91.9% |
| yes | outer | 7,630,654 | 7,396,043 | -3.1% |

Share of all trips that start or end in the toll zone: 2023: 36.5%, 2024: 34.8%, 2025: 33.0%, 2026: 30.8%.

![Borough shares](figures/borough_shares.png)

### Estimated effects

| Method | Estimate | 95% interval | p | Notes |
|---|---|---|---|---|
| DiD, primary | -18.7% | -20.1% to -17.4% | < 0.001 (wild) | zone-clustered |
| DiD, two-way clustered | -18.7% | -20.3% to -17.1% | < 0.001 | zone and date |
| Synthetic control | -12.4% | n/a | 0.144 (placebo rank) | pre-fit RMSPE 0.058 |
| Interrupted time series (level) | -0.6% | -5.8% to +4.9% | 0.834 | toll zone only; descriptive |
| Doubly robust DiD | -11.1% | -17.9% to -3.6% | n/a | **not supported:** 100% of toll-zone zones have propensity > 0.95 |

![Event study](figures/event_study.png)

Parallel-trends test (twelve 2023 placebo months): wild bootstrap p = < 0.001; analytic F p = < 0.001 (known to over-reject here).

![Synthetic control](figures/synthetic_control.png)

### Secondary outcomes (same DiD design)

| Outcome | Estimate | 95% interval | Wild p |
|---|---|---|---|
| Median wait, request to pickup | -6.7% | -7.3% to -6.1% | < 0.001 |
| Median trip duration | +4.1% | +3.4% to +4.7% | < 0.001 |
| Speed, trips staying inside the group | +0.4% | +0.0% to +0.8% | 0.035 |

Independent cross-check: not available. The saved MTA speed file has no 2026 months.

![MTA speeds](figures/mta_speeds.png)

## 5. Assumption tests, placebos and robustness

![Robustness](figures/robustness.png)

| Check | Estimate | 95% interval | Wild p | Zones (treated / control) |
|---|---|---|---|---|
| Announcement window (14 Nov 2024 - 4 Jan 2025) dropped | -19.1% | -20.4% to -17.7% | 0.001 | 38 / 187 |
| Placebo date: 7 Jan 2024 (2023-24 data only) | -9.3% | -10.7% to -7.9% | 0.001 | 38 / 187 |
| Placebo geography: Downtown Brooklyn treated | -6.0% | -7.4% to -4.6% | 0.044 | 4 / 183 |
| Spillover: Manhattan above 60th St vs control | -8.9% | -10.8% to -6.9% | 0.001 | 28 / 187 |
| Spillover: JFK and LaGuardia pickups vs control | -13.4% | -21.8% to -4.0% | 0.159 | 2 / 187 |
| Controls without zones across the river | -19.0% | -20.3% to -17.6% | 0.001 | 38 / 170 |
| Weekends only | -19.0% | -20.3% to -17.6% | 0.001 | 38 / 187 |
| Weekdays only | -18.7% | -20.0% to -17.2% | 0.001 | 38 / 187 |
| Overnight pickups (0-5 h) only | -16.6% | -19.0% to -14.1% | 0.001 | 37 / 181 |
| Outcome in trips (levels), not logs | -474.1 trips/zone-day (-10.3% of the treated pre mean) | -543.2 to -405.0 | 0.001 | 38 / 187 |
| Januaries dropped | -18.2% | -19.6% to -16.9% | 0.001 | 38 / 187 |
| Weekly instead of daily data | -18.8% | -20.1% to -17.4% | 0.001 | 38 / 187 |
| Zones weighted by pre-period volume | -17.1% | -18.4% to -15.8% | n/a | 38 / 187 |
| Controls without the Bronx | -18.7% | -20.1% to -17.3% | 0.001 | 38 / 145 |
| Controls without Brooklyn | -20.0% | -21.2% to -18.7% | 0.001 | 38 / 126 |
| Controls without Queens | -17.7% | -19.1% to -16.3% | 0.001 | 38 / 121 |
| Controls without Staten Island | -18.5% | -19.9% to -17.2% | 0.001 | 38 / 169 |

**Rule for causal language (pre-registered):**

- **not met**: `parallel_trends_not_rejected`
- met: `anticipation_clean`
- **not met**: `placebo_date_clean`
- **not met**: `placebo_geography_clean`
- met: `weekend_sign_agrees`

## 6. Interpretation

*Written after the results above were computed.*

**What the longer period shows.** The gap between the toll zone and the control zones did not
settle at its 2025 level. It kept widening. Against the same January-to-October months of 2024,
toll-zone pickups relative to the controls were +10.2% in 2023, −9.7% in 2025 and −20.1% in 2026. The pre-registered persistence measure, the change from 2025 to 2026, is
−11.5% (95% CI −12.5% to −10.6%).

**Why the larger estimate is not stronger evidence for the charge.** The primary estimate grew
from −14.3% in the 2025 study to −18.7% here. The zone lost ground to the controls in each of the
three year-to-year comparisons, by similar amounts:

| Comparison (January to October) | Change in the gap, log units | Charge in force |
|---|---|---|
| 2023 to 2024 | −0.097 | In neither year |
| 2024 to 2025 | −0.102 | Starts in the second year |
| 2025 to 2026 | −0.123 | In both years |

The zone lost about as much ground in the year before the charge as in the year the charge began.
A one-time drop caused by the charge would show up as a larger step in 2025 and then level off; the
data show neither. An effect that grows over time could also widen the gap in 2026, and these data
cannot rule that out, but it would not explain the 2023-to-2024 decline.

**A rough calculation made after seeing the results** (not pre-registered, not an estimate of the
charge's effect): if the 2023-to-2024 change simply repeated every year, the primary comparison
would show about −17% over this period with no effect of the charge at all. The estimate is −18.7%.

**The rule for causal language fails on the same three conditions as in the 2025 study.** Parallel
trends are rejected, the placebo start in January 2024 gives −9.3%, and Downtown Brooklyn, which was
never charged, shows −6.0% (p = 0.044). The placebo-date check uses only data from before the
announcement and reproduces the 2025 study's value exactly, as the plan required. The breakdown
value rose from 1.15 to 1.57. That is not reassurance here: it compares the estimate with the
largest single placebo month, while a continuing trend adds a larger violation every year.

**Other estimators.** The synthetic control's gap is −12.4% and is not distinguishable from the
gaps of untreated zones (placebo p = 0.14); its gap also drifts before the charge and keeps
widening after it. The interrupted time series on the toll zone alone finds no level change in
January 2025 (−0.6%, 95% CI −5.8% to +4.9%). The doubly robust estimate (−11.1%) is not
supported, because every toll-zone zone fails the overlap check.

**Much of the relative decline is growth elsewhere.** From 2024 to 2026, trips picked up in the toll
zone fell 4.7%, while outer-borough trips that do not touch the zone rose 15.6%. The share of all
trips that start or end in the zone fell every year: 36.5%, 34.8%, 33.0% and 30.8% (5 January to
31 October, 2023 to 2026).

**January and February 2026 stand out.** Their gaps are the widest of the study (−25% and −28%
against 2024); March to October 2026 range from −16% to −21%. The same two months had the
largest forecast errors in the 2026 forecasting test. The cause was not investigated.

**Secondary outcomes.** Relative to the controls, median wait fell 6.7% and median trip duration
rose 4.1%. The speed of trips inside their area group rose 0.4% (95% CI +0.0% to +0.8%), less than
the 1.7% of the 2025 study. There is no 2026 MTA speed file to check it against.

**Conclusion.** Ten more months answer the persistence question but not the causal one. The
toll zone's relative decline continued through October 2026, at a pace similar to the one before the
charge. These data do not show a separate effect of the charge, and they do not show that there
was none.

## 7. Limitations

- **Completed trips only.** Requests that were never served are not recorded, so changes in demand and in unmet demand cannot be separated.
- **The policy is a bundle.** The rider charge, the private-car toll and lighter traffic arrive together; their separate effects are not identified. The overnight check narrows this only slightly.
- **Return-to-office orders coincide** with the start date and fall mostly on toll-zone offices. The weekend check reduces but cannot remove that confounding.
- **Spillovers.** Control trips can pass through the zone (the geography table measures how often they were charged), and drivers move between areas, so wait times and speeds are equilibrium outcomes for the whole city.
- **One treated region, one start date.** Inference relies on zone-level variation and placebo comparisons, not on repeated policy changes.
- **Twenty-two post-policy months,** with November and December seen once after the charge, not twice.

## 8. Reproduce

```
metropulse --profile extended policy --stage aggregate --extension
metropulse --profile extended policy --stage analyse --extension
metropulse --profile extended policy --stage report --extension
```
