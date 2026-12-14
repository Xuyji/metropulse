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
