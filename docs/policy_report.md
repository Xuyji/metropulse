# Congestion pricing and ride-hail pickups in Manhattan's toll zone

*A policy research report. Pre-registered plan: [ADR-0015](adr/0015-phase3-congestion-pricing-causal-protocol.md).
Every number is from `reports/generated/actual/extended/phase3/phase3_results.json` (run at
`8b597a2`, code committed), except the 2026 extension's, which are from `phase3_2026/`; the generated technical report with figures is
`reports/generated/actual/extended/phase3/phase3_report.md`. Formulas: [math.md](math.md) §3.*

## Summary

On 5 January 2025 New York began charging vehicles entering Manhattan below 60th Street. Ride-hail
pickups in the 38 taxi zones inside the charge area fell **14.3%** (95% CI −15.6% to −13.0%)
relative to 187 outer-borough zones. The pre-registered rule for causal language fails on three
of five conditions, so this is reported as a **difference-in-differences association, not an
effect of the charge**: the toll zone was already losing share at a similar rate before the
charge, and estimators that model that earlier path find between about −10% and no change.

A pre-registered extension to October 2026 finds the gap still widening, at a pace similar to the
one before the charge ([below](#the-2026-extension)).

## Question and design

- **Question:** did ride-hail pickups in the charge area change, relative to comparable areas,
  after the charge began?
- **Unit:** pickup zone × day, 2023-01-01 to 2025-12-31 (246,598 zone-days).
- **Treated:** the 38 taxi zones in the congestion relief zone, all trips picked up there.
- **Controls:** 187 outer-borough zones, counting only trips that start and end in the outer
  boroughs, so no control trip pays the charge. Zones need 20 daily trips before the policy;
  this excludes 4 of 191 outer-borough zones (0.005% of their trips) and no treated zone.
- **Model:** log daily pickups with zone, date and group × week-of-year fixed effects;
  standard errors clustered by zone; restricted wild cluster bootstrap (9,999 draws; 999 for
  checks, so the smallest reportable p-values are 0.0001 and 0.001).
- **Rule (written before the results):** "causal estimate" only if parallel trends are not
  rejected, there is no anticipation, a placebo date and a placebo area are both clean, and
  weekends agree in sign. Otherwise "difference-in-differences association".

## Results

| Estimate | Change in pickups | 95% CI | p |
|---|---|---|---|
| **Primary DiD** | **−14.3%** | −15.6% to −13.0% | ≤ 0.0001 |
| Anticipation window (2024-11-14 to 2025-01-04) dropped | −14.7% | −16.0% to −13.3% | ≤ 0.001 |
| Weekdays / weekends only | −13.9% / −15.4% | | ≤ 0.001 |
| Overnight 0–5 h only | −12.8% | −14.9% to −10.6% | ≤ 0.001 |
| January dropped / weekly data / volume-weighted | −14.1% / −14.2% / −12.9% | | |
| Controls without Bronx / Brooklyn / Queens / Staten Island / river-adjacent zones | −14.3% / −15.3% / −13.5% / −14.1% / −14.5% | | ≤ 0.001 |
| In trips rather than logs | −370 trips per zone-day, −8.1% of the treated pre-period mean | −9.4% to −6.7% | ≤ 0.001 |

The association is stable across specifications: −12.9% to −15.4%.

### Checks of the identifying assumptions

| Condition | Result | Holds? |
|---|---|---|
| Parallel trends (2023 months vs the 2024 baseline, joint wild bootstrap) | Rejected, p ≤ 0.0001; the largest pre-period deviation is 0.121 log points | **No** |
| No anticipation | Dropping the announcement window leaves −14.7% | Yes |
| Placebo date (fake start 2024-01-07) | −9.3% (−10.7% to −7.9%), p ≤ 0.001 | **No** |
| Placebo area (Downtown Brooklyn, never charged) | −3.7% (−4.8% to −2.5%), p = 0.046 | **No** |
| Weekends agree in sign | −15.4% | Yes |

**Sensitivity:** the breakdown value is 1.15, so the interval includes zero once a post-period
trend violation of 1.15 times the largest pre-period deviation is allowed. A continuation of the
2023→2024 decline is a violation of about that size.

### Estimators that model the earlier path

| Estimator | Change | Uncertainty | Note |
|---|---|---|---|
| Synthetic control (mean per toll zone vs 186 donors) | −9.6% | placebo p = 0.25 | Pre-period RMSPE 0.058 on the log scale, a looser fit than most placebo zones; the registered ratio does not separate it from them |
| Interrupted time series, toll zone only | +0.6% | −7.1% to +8.9%, p = 0.89 | No level change at the start date |
| Doubly robust DiD | −6.4% | −10.4% to −2.3% | Covariate overlap not supported: rests on extrapolation |

### Spillovers and secondary outcomes (associations)

- **Manhattan north of the zone:** −6.4% (−8.3% to −4.4%).
- **Airports:** −9.2% (−18.2% to +0.8%), p = 0.19, with 2 zones; the bootstrap is unreliable
  with so few treated clusters.
- **Median pickup wait** −5.2% (−5.6% to −4.7%), **median trip duration** +1.5% (+1.0% to
  +2.0%), **speed of trips that stay inside their area group** +1.7% (+1.4% to +2.0%), all relative to controls.
  The MTA's published speed change for the zone in 2025 (+3.1%) points the same way.
- **Context:** trips that start or end in the toll zone were 36.3% of all trips in 2023, 34.6% in
  2024 and 32.7% in 2025. Toll-zone pickups alone were 27.8%, 26.4% and 24.9%.

## Interpretation

Ride-hail activity in the toll zone was lower in 2025 than the control zones would predict, but it
was already falling relative to them at a similar rate before the charge: with 2024 as the
baseline, 2023 sits about 10% above and 2025 about 10% below. The primary estimate compares 2025
with 2023 and 2024 pooled, so it includes part of the earlier decline. **These data cannot
separate the effect of the charge from that trend.** An upper reading is about −14%; readings
that model the earlier path range from about −10% to no change. The full interpretation, written
after the results, is [policy/interpretation.md](policy/interpretation.md).

## The 2026 extension

A separate, pre-registered study (ADR-0015 amendment 13) with the same design and ten more months,
to 31 October 2026. It does not replace the results above.

| Quantity | 2025 study | Extension |
|---|---|---|
| Primary DiD | −14.3% (−15.6% to −13.0%) | −18.7% (−20.1% to −17.4%) |
| Placebo date (fake start 2024-01-07) | −9.3% | −9.3% (same data, reproduced exactly) |
| Placebo area (Downtown Brooklyn) | −3.7%, p = 0.046 | −6.0%, p = 0.044 |
| Synthetic control | −9.6%, placebo p = 0.25 | −12.4%, placebo p = 0.14 |
| Interrupted time series, level | +0.6% | −0.6% (−5.8% to +4.9%) |
| Causal-language conditions failed | 3 of 5 | The same 3 of 5 |

**The decline continued.** Against the same January-to-October months of 2024, the gap was +10.2% in
2023, −9.7% in 2025 and −20.1% in 2026; the change from 2025 to 2026 is −11.5% (−12.5% to −10.6%).
The zone lost about as much ground from 2023 to 2024, before the charge, as in either later year.
The larger headline is therefore not stronger evidence for the charge. An effect that builds over
time cannot be ruled out. Full interpretation:
[policy/interpretation_2026.md](policy/interpretation_2026.md); generated report:
`reports/generated/actual/extended/phase3_2026/phase3_report.md`.

## What would change the conclusion

- **A design with a credible counterfactual trend,** for example a comparison group whose
  pre-2025 path matches the zone's, or data on the decisions of riders and drivers (not public).

## Limitations

- **Completed trips only:** unserved requests are not recorded, so demand and supply changes
  cannot be separated.
- **Two companies;** taxis, transit and walking are not in the data.
- **Concurrent changes in 2025** (return to office, fares, the companies' own pricing) are not
  observed and may differ between the zone and the outer boroughs.
- **Twelve post-policy months** in the main study, twenty-two in the extension.
- **Two post-result corrections,** both disclosed in ADR-0015: the synthetic control's treated
  series (amendment 8) and the reproducibility of medians and bootstrap draws (amendments 9–10).
  Neither changes the verdict.
