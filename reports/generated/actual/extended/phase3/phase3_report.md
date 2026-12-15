# Congestion pricing and ride-hail activity in New York City

*MetroPulse Phase 3 policy analysis. Pre-registered plan: [ADR-0015](../../../../../docs/adr/0015-phase3-congestion-pricing-causal-protocol.md). Generated from `phase3_results.json` (commit `8b597a2`).*

## Summary

- **Status of the headline estimate: difference-in-differences association.** Conditions not met: `parallel_trends_not_rejected`, `placebo_date_clean`, `placebo_geography_clean`.
- **Completed trips picked up in the toll zone**, relative to trips within the outer boroughs, after seasonal adjustment: -14.3% (95% CI -15.6% to -13.0%); wild cluster bootstrap p = < 0.001; 38 toll-zone and 187 control zones.
- **Parallel trends (2023 vs 2024 placebo months):** wild bootstrap joint p = < 0.001; largest placebo month 12.9%. Breakdown value M = 1.15 (post-period trend violation, as a multiple of the largest pre-period one, that would make the interval include 0).
- **Synthetic control:** mean post-period gap -9.6%; placebo p = 0.251 across 186 donor zones (treated series: mean weekly trips per toll-zone zone (ADR-0015 amendment 8)).
  As registered, the treated series was the sum over toll-zone zones; its pre-period fit failed (pre-fit RMSPE 3.16 log units), so the mean per zone is used instead (ADR-0015 amendment 8, a correction made after seeing results).
- **Wait to pickup:** -5.2% (95% CI -5.6% to -4.7%). **Trip duration:** +1.5% (95% CI +1.0% to +2.0%). **Speed of trips inside each group:** +1.7% (95% CI +1.4% to +2.0%).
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

Completed Uber and Lyft trips from the TLC High Volume FHV records, 2023-01-01 to 2025-12-31 (246,598 zone-days in the main panel). The 2026 records are the forecasting holdout and were not read. The toll zone is the MTA's list of 38 taxi zones ([data.ny.gov yfdc-w5jh](https://data.ny.gov/d/yfdc-w5jh)).

**Does the geography match who was charged?** Share of 2025 trips carrying the charge, by pickup and drop-off class (charged trips that neither start nor end in the zone passed through it):

| Pickup class | Drop-off class | Trips | Charged share |
|---|---|---|---|
| airport | airport | 210,107 | 3.1% |
| airport | cbd | 2,924,481 | 97.9% |
| airport | manhattan_north | 921,984 | 13.9% |
| airport | other | 1,478,645 | 8.5% |
| airport | outer | 3,362,425 | 0.1% |
| cbd | airport | 4,845,005 | 99.5% |
| cbd | cbd | 33,800,195 | 99.4% |
| cbd | manhattan_north | 6,801,777 | 98.3% |
| cbd | other | 3,842,480 | 98.9% |
| cbd | outer | 10,850,461 | 98.6% |
| manhattan_north | airport | 1,625,600 | 29.7% |
| manhattan_north | cbd | 6,745,746 | 98.0% |
| manhattan_north | manhattan_north | 12,921,214 | 5.9% |
| manhattan_north | other | 1,142,753 | 29.9% |
| manhattan_north | outer | 6,712,136 | 19.0% |
| other | airport | 349 | 3.2% |
| other | cbd | 252 | 96.8% |
| other | manhattan_north | 253 | 5.1% |
| other | other | 3,802 | 3.6% |
| other | outer | 5,623 | 0.1% |
| outer | airport | 5,429,519 | 3.6% |
| outer | cbd | 9,149,692 | 98.5% |
| outer | manhattan_north | 6,674,750 | 12.4% |
| outer | other | 4,500,263 | 9.2% |
| outer | outer | 117,162,230 | 0.1% |

## 3. Methodology

Units are pickup zones $z$ and days $t$. Treated units are the toll-zone pickup zones (all their trips are charged). Control units are outer-borough pickup zones, counting only trips that also end in the outer boroughs away from the airports, which are never charged unless they pass through the zone. $y_{zt}$ is the log of completed trips.

**Difference in differences (primary).**

$$y_{zt} = \alpha_z + \lambda_t + \gamma_{g(z),\,w(t)} + \beta\, D_z \mathbb{1}[t \ge \text{5 Jan 2025}] + \varepsilon_{zt}$$

$\alpha_z$ zone effects; $\lambda_t$ date effects (weather, holidays, citywide prices); $\gamma_{g,w}$ separate week-of-year seasonality for the treated and control groups, identified from two pre-policy seasons. $\beta$ is the average change in log trips for treated zones relative to the counterfactual implied by the controls; $e^{\beta}-1$ is reported. Fixed effects are absorbed by alternating projections.

**Event study (year over year).** Seasonality enters as group $\times$ month-of-year effects, and $D_z \times \text{month}$ indicators exist for 2023 and 2025 only, so 2024 is the baseline year:

$$y_{zt} = \alpha_z + \lambda_t + \gamma_{g(z),\,m(t)} + \sum_{k \in 2023,\,2025} \delta_k\, D_z \mathbb{1}[t \in k] + \varepsilon_{zt}$$

$\delta_k$ for a 2025 month is the policy-year change relative to the same month of 2024; $\delta_k$ for a 2023 month is a placebo, and $H_0: \delta_{2023\text{-}01} = \dots = \delta_{2023\text{-}12} = 0$ is the parallel-trends test. A version with an indicator for every month was rejected before any real data were used: on synthetic data it absorbed the seasonality (ADR-0015, amendment 1).

**Inference.** Errors are clustered by zone (CR1). Every headline p-value is a restricted wild cluster bootstrap (Rademacher weights, 9,999 draws, null imposed). The joint pre-trend test is also bootstrapped: on synthetic data with no pre-trend, the analytic cluster-robust F test rejected 45% of the time at the 5% level, the bootstrap 5% (ADR-0015, amendment 2). Two-way clustering by zone and date is reported as a check.

**Sensitivity to pre-trends** (relative magnitudes, after Rambachan and Roth 2023): allowing the post-period violation of parallel trends to be up to $M$ times the largest placebo-month deviation, the breakdown value is $M^* = (|\hat\beta| - 1.96\,\widehat{se}) / \max_k |\hat\delta_k^{2023}|$.

**Synthetic control** (Abadie, Diamond and Hainmueller 2010). Weights $w \ge 0$, $\sum w_j = 1$ minimise $\sum_{t \in \text{pre}} (Y_{1t} - \sum_j w_j Y_{jt})^2$ over weekly log trips, fitted on 2023-01 to 2024-10. Inference: each control zone in turn is treated as if tolled; the p-value is the rank of the toll zone's post/pre RMSPE ratio among all units.

**Interrupted time series.** Weekly toll-zone log trips on a trend, a level change and a slope change at 5 January 2025, and three annual Fourier pairs, with Newey-West errors. It has no control group, so it is descriptive unless nothing else changed that week.

**Doubly robust DiD** (Sant'Anna and Zhao 2020). With $\Delta Y_z$ the change in mean log trips (2025 vs 2024, same dates), propensity $p(X)$ and outcome model $m_0(X)$ fitted on controls,

$$\hat\tau = \frac{1}{n}\sum_z \Big[\frac{D_z}{\bar D} - \frac{p(X_z)(1-D_z) / (1-p(X_z))}{\overline{p(1-D)/(1-p)}}\Big]\,\big(\Delta Y_z - m_0(X_z)\big).$$

Covariates: 2023 log volume, 2023-24 growth, airport share and Manhattan-bound share of trips. Overlap is checked first; the estimate is shown as a result only if it holds.

## 4. Results

### Descriptive changes (no control group)

![Weekly trends](figures/weekly_trends.png)

Year-over-year change in completed trips, 5 Jan - 31 Dec 2025 vs the same dates of 2024 (29 February excluded):

| Trip touches toll zone | Pickup class | 2024 | 2025 | Change |
|---|---|---|---|---|
| no | airport | 6,042,989 | 5,973,161 | -1.2% |
| no | manhattan_north | 22,157,689 | 22,401,703 | +1.1% |
| no | other | 9,142 | 10,027 | +9.7% |
| no | outer | 126,451,894 | 133,766,762 | +5.8% |
| yes | airport | 2,899,629 | 2,924,481 | +0.9% |
| yes | cbd | 62,399,614 | 60,139,918 | -3.6% |
| yes | manhattan_north | 7,470,364 | 6,745,746 | -9.7% |
| yes | other | 180 | 252 | +40.0% |
| yes | outer | 9,141,096 | 9,149,692 | +0.1% |

Share of all trips that start or end in the toll zone: 2023: 36.3%, 2024: 34.6%, 2025: 32.7%.

![Borough shares](figures/borough_shares.png)

### Estimated effects

| Method | Estimate | 95% interval | p | Notes |
|---|---|---|---|---|
| DiD, primary | -14.3% | -15.6% to -13.0% | < 0.001 (wild) | zone-clustered |
| DiD, two-way clustered | -14.3% | -15.9% to -12.7% | < 0.001 | zone and date |
| Synthetic control | -9.6% | n/a | 0.251 (placebo rank) | pre-fit RMSPE 0.058 |
| Interrupted time series (level) | +0.6% | -7.1% to +8.9% | 0.891 | toll zone only; descriptive |
| Doubly robust DiD | -6.4% | -10.4% to -2.3% | n/a | **not supported:** 100% of toll-zone zones have propensity > 0.95 |

![Event study](figures/event_study.png)

Parallel-trends test (twelve 2023 placebo months): wild bootstrap p = < 0.001; analytic F p = < 0.001 (known to over-reject here).

![Synthetic control](figures/synthetic_control.png)

### Secondary outcomes (same DiD design)

| Outcome | Estimate | 95% interval | Wild p |
|---|---|---|---|
| Median wait, request to pickup | -5.2% | -5.6% to -4.7% | < 0.001 |
| Median trip duration | +1.5% | +1.0% to +2.0% | < 0.001 |
| Speed, trips staying inside the group | +1.7% | +1.4% to +2.0% | < 0.001 |

Independent cross-check: MTA's published taxi and FHV speeds changed by CBD +3.1%, CBD Adjacent -1.1%, Greater NYC -0.9% (2025 vs the same months of 2024, 8 months).

![MTA speeds](figures/mta_speeds.png)

## 5. Assumption tests, placebos and robustness

![Robustness](figures/robustness.png)

| Check | Estimate | 95% interval | Wild p | Zones (treated / control) |
|---|---|---|---|---|
| Announcement window (14 Nov 2024 - 4 Jan 2025) dropped | -14.7% | -16.0% to -13.3% | 0.001 | 38 / 187 |
| Placebo date: 7 Jan 2024 (2023-24 data only) | -9.3% | -10.7% to -7.9% | 0.001 | 38 / 187 |
| Placebo geography: Downtown Brooklyn treated | -3.7% | -4.8% to -2.5% | 0.046 | 4 / 183 |
| Spillover: Manhattan above 60th St vs control | -6.4% | -8.3% to -4.4% | 0.001 | 28 / 187 |
| Spillover: JFK and LaGuardia pickups vs control | -9.2% | -18.2% to +0.8% | 0.190 | 2 / 187 |
| Controls without zones across the river | -14.5% | -15.8% to -13.2% | 0.001 | 38 / 170 |
| Weekends only | -15.4% | -16.6% to -14.1% | 0.001 | 38 / 187 |
| Weekdays only | -13.9% | -15.3% to -12.4% | 0.001 | 38 / 187 |
| Overnight pickups (0-5 h) only | -12.8% | -14.9% to -10.6% | 0.001 | 37 / 181 |
| Outcome in trips (levels), not logs | -370.4 trips/zone-day (-8.1% of the treated pre mean) | -432.8 to -307.9 | 0.001 | 38 / 187 |
| Januaries dropped | -14.1% | -15.4% to -12.7% | 0.001 | 38 / 187 |
| Weekly instead of daily data | -14.2% | -15.6% to -12.9% | 0.001 | 38 / 187 |
| Zones weighted by pre-period volume | -12.9% | -14.0% to -11.7% | n/a | 38 / 187 |
| Controls without the Bronx | -14.3% | -15.7% to -12.9% | 0.001 | 38 / 145 |
| Controls without Brooklyn | -15.3% | -16.7% to -14.0% | 0.001 | 38 / 126 |
| Controls without Queens | -13.5% | -14.9% to -12.2% | 0.001 | 38 / 121 |
| Controls without Staten Island | -14.1% | -15.4% to -12.8% | 0.001 | 38 / 169 |

**Rule for causal language (pre-registered):**

- **not met**: `parallel_trends_not_rejected`
- met: `anticipation_clean`
- **not met**: `placebo_date_clean`
- **not met**: `placebo_geography_clean`
- met: `weekend_sign_agrees`

## 6. Interpretation

*Written after the results above were computed.*

**What the data show.** Ride-hail pickups in the 38 toll-zone zones fell relative to the 187
control zones after congestion pricing started on 5 January 2025: the pre-registered primary
estimate is −14.3% (95% CI −15.6% to −13.0%). The size of this association is stable across the
robustness checks (−12.9% to −15.4% when control boroughs are dropped, January is excluded,
weekends or weekdays are taken alone, the data are aggregated weekly, or zones are weighted
by volume), and the overnight hours alone give −12.8%.

**Why this is not a causal estimate.** The pre-registered rule for causal language fails on
three of five conditions, and the failures point the same way: the toll zone was already losing
share before the charge.

- The event study uses 2024 as its baseline. Every month of 2023 sits above it (mean +10.2%
  relative to 2024), and every month of 2025 sits below it (mean −10.0%). The relative decline
  from 2024 to 2025 is about the same size as the decline from 2023 to 2024, when there was no
  charge. The primary −14.3% compares 2025 with 2023 and 2024 pooled, so it includes part of that
  earlier decline.
- The placebo start in January 2024 gives −9.3%, and the descriptive share of trips
  that start or end in the toll zone fell from 36.3% (2023) to 34.6% (2024) to 32.7% (2025).
- The sensitivity bound gives a breakdown M of 1.15: the interval includes zero once a
  post-period trend violation of 1.15 times the largest pre-period deviation is allowed. A
  continuation of the 2023→2024 decline is a violation of about that size.
- Downtown Brooklyn, which was never charged, also shows a relative fall (−3.7%, p = 0.046),
  so the control comparison picks up some change that is not the toll.

**Estimators that model the earlier path.** The two estimators that use the pre-period path
rather than a pooled pre-period mean find a smaller or no effect. The interrupted time series
on the toll zone alone gives +0.6% (95% CI −7.1% to +8.9%). The synthetic control, rebuilt on
the mean per toll-zone zone after its scale error was found (ADR-0015 amendment 8, a
post-result correction), has a pre-period RMSPE of 0.058 on the log scale, a looser fit than most
placebo zones get. Its gap already drifts before the charge (mean +0.03 log units in 2023, −0.04
in 2024), so the post-period gap of −9.6% includes part of that drift. That gap ranks 47th of 187 in the placebo distribution
(p = 0.25), so on the registered
statistic, the post/pre RMSPE ratio, it cannot be told apart from untreated zones. The doubly robust
estimate is −6.4% (95% CI −10.4% to −2.3%), but covariate overlap is not supported, so it rests
on extrapolation.

**Secondary outcomes.** Median wait fell 5.2%, median trip duration rose 1.5%, and the speed of
trips that stay inside their area group rose 1.7%, all relative to controls. These are associations under the same
failed conditions. The speed change agrees in direction with the MTA's published CBD speed
change for 2025 (+3.1%), which is a separate source.

**Conclusion.** Ride-hail activity in the toll zone was lower in 2025 than the control zones
would predict, but it was already falling relative to them at a similar rate before the charge.
These data do not separate the effect of the charge from that existing trend. An upper reading
is about −14% (pooled pre-period); readings that model the earlier path range from about −10%
to no change. The 2026 holdout will show whether the 2025 level persists or the decline
continues, but it cannot resolve the identification problem by itself.

## 7. Limitations

- **Completed trips only.** Requests that were never served are not recorded, so changes in demand and in unmet demand cannot be separated.
- **The policy is a bundle.** The rider charge, the private-car toll and lighter traffic arrive together; their separate effects are not identified. The overnight check narrows this only slightly.
- **Return-to-office orders coincide** with the start date and fall mostly on toll-zone offices. The weekend check reduces but cannot remove that confounding.
- **Spillovers.** Control trips can pass through the zone (the geography table measures how often they were charged), and drivers move between areas, so wait times and speeds are equilibrium outcomes for the whole city.
- **One treated region, one start date.** Inference relies on zone-level variation and placebo comparisons, not on repeated policy changes.
- **Twelve post-policy months.** 2026 is excluded until the forecasting holdout is scored; the 2026 extension will be reported separately with this same plan.

## 8. Reproduce

```
metropulse --profile extended policy --stage aggregate
metropulse --profile extended policy --stage analyse
metropulse --profile extended policy --stage report
```
