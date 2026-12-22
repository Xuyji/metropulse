# Executive report: what MetroPulse supports deciding

For a reader who needs the conclusions, their strength and their limits. The technical detail is
in [research_report.md](research_report.md); every number comes from a committed result file.
Evidence labels: **verified** (scored on data no choice was tuned on), **development** (2025 data
that also informed a choice), **association** (observational, not causal), **SIMULATED**
(inside a model with assumed supply and costs).

## The decision problem

A ride-hail operator wants to know, for each of New York City's 263 taxi zones and each hour,
how many pickups to expect 1 to 24 hours ahead, how sure to be, and whether better forecasts
change where idle vehicles should wait. The evidence base is 715.5 million public trip records
from 2023–2025.

## Answers

| Question | Answer | Strength |
|---|---|---|
| Can hourly zone demand be forecast usefully? | Yes. WAPE 10.3% one hour ahead, **0.67× the error of "same hour last week"** (95% interval 0.63–0.71), on a 2025 test year scored once | **Verified** |
| Does more modelling effort pay? | Little. Of 11 alternatives (other boosting libraries, ensembles, reconciliation, graph features), two beat the current model, both graph features; the better one (flow-weighted upstream demand) lowered error 0.8% | Development |
| Does weather, transit, sports or event data help? | No. None of eight external sources improved accuracy; even the observed weather at the target hour (temperature, rain, snow depth) made it worse | Development |
| Can uncertainty be stated reliably? | Citywide yes, zone by zone no. 80% intervals covered 80.3% of 2025 outcomes, and 79.2% near holidays, where the previous method covered 72.6%. But 33% of zones fall outside 75–85%, and the airports are far below: 52.9% at LaGuardia, 59.5% at JFK | Development |
| Did the 2025 congestion charge reduce ride-hail pickups in the zone? | Pickups fell 14.3% relative to outer-borough zones, but they were already falling about as fast the year before. The decline continued in 2026. The data cannot separate the charge from that trend | **Association** |
| Do better forecasts improve vehicle positioning? | In the earlier simulation, a forecast-driven plan left 1.2–1.7 points less demand unmet than a static plan in 5 of 7 periods, and lost over the year-end holidays | **SIMULATED** |
| Did it hold up on data no one had seen? | Yes, relative to the baseline. January to October 2026, scored once: no detectable loss of skill against 2025 (ratio 0.993, 95% interval 0.919–1.071), 80% intervals covered 79.4%. Raw WAPE rose from 11.1% to 11.8%; January and February were the weak months (15.5% and 14.0%) | **Verified** |
| Is monthly retraining worth it? | Not on this evidence. Refitting every month changed error by +0.4% against a model left alone for ten months (−0.0% to +0.8%) | **Verified** |
| Which planner should use the forecasts? | Planning several hours ahead on the point forecast cost 2.1% less per simulated day than planning one hour at a time, and 10.2% less than a static plan, over 86 days of 2025. Planners that hedge against forecast error (stochastic, CVaR, robust) did not help. Replayed on 70 days of 2026, the same planner was again cheaper than the static plan, by 9.7% | **SIMULATED** |

## What to do with this

1. **Use the forecaster with its intervals for 1–24 h planning.** Monthly refits brought no
   measurable gain over ten months of 2026. Plan with
   the interval, not the point: 80% intervals average 38 trips wide (49 in zones with over
   50 trips an hour). Do not rely on the intervals at LaGuardia or JFK, where they are far too narrow.
2. **Do not buy external data feeds for this purpose.** The evidence says they add cost and no
   accuracy at these horizons.
3. **Treat holidays and low-volume zones separately.** Holidays are the weakest regular period
   (WAPE 14–19%); in zones under 10 trips an hour, most error is chance and no model reduced it.
4. **Do not cite the congestion-pricing number as an effect of the charge.** It is a correlation
   that fails the pre-registered tests for a causal claim.
5. **Validate before operational use.** Forecast accuracy held on 2026, but the positioning results come
   from a simulator with assumed fleet size and costs, not from operations.

## Monitoring (Phase 6, replay of 2025)

Thresholds set on 2024 caught nothing systematic in 2025: most alert families stayed near or
under their budget of one false alert per 26 weeks. The serving check found no difference
between training and serving features. One of seven end-of-year quality gates failed:
interval coverage fell to 70.9% in the week between Christmas and New Year, which the holiday
regime does not cover. Trip-duration checks also alert every March and November, an artifact of
the daylight-saving change.

## What the 2026 test leaves open

- **One winter.** Intervals covered only 72% of outcomes in January 2026 and 75% in February, and
  the monitors alerted in those weeks. The cause was not established, and one year cannot show
  whether it will recur.
- **No December.** In 2025 most of the benefit of monthly refits came from December; the 2026 data
  stop in October.
- **The graph features' gain is small.** Left unrefitted, the adopted model beat the plain one by 0.4% on
  2026, half the 0.8% seen when it was chosen; with monthly refits the gain disappeared.

## Risks

| Risk | Mitigation in place |
|---|---|
| Results look better than they are because the same data chose and scored the model | 2026 held out behind a hash-checked freeze and scored once; Bonferroni and Holm corrections everywhere a choice is made |
| Demand shifts (policy, market) | Monthly refits; drift and coverage monitors with calibrated false-alert rates |
| Unserved demand is invisible in the data | Stated everywhere; minimum service levels for low-volume zones in the simulator |
| Numbers in documents drift from results | Tests compare documented numbers with result files; [provenance.md](provenance.md) is generated |

Related: [policy_report.md](policy_report.md) (congestion pricing),
[decision_memo.md](decision_memo.md) (simulated positioning, original study),
[model_cards/](model_cards/), [assumptions.md](assumptions.md).
