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
| Can uncertainty be stated reliably? | Yes. 80% intervals covered 80.3% of 2025 outcomes, and 79.2% near holidays, where the previous method covered 72.6% | Development |
| Did the 2025 congestion charge reduce ride-hail pickups in the zone? | Pickups fell 14.3% relative to outer-borough zones, but they were already falling about as fast the year before. The data cannot separate the charge from that trend | **Association** |
| Do better forecasts improve vehicle positioning? | In the earlier simulation, a forecast-driven plan left 1.2–1.7 points less demand unmet than a static plan in 5 of 7 periods, and lost over the year-end holidays | **SIMULATED** |
| Which planner should use the forecasts? | Planning several hours ahead on the point forecast cost 2.1% less per simulated day than planning one hour at a time, and 10.2% less than a static plan, over 86 days of 2025. Planners that hedge against forecast error (stochastic, CVaR, robust) did not help | **SIMULATED** |

## What to do with this

1. **Use the adopted forecaster with its intervals for 1–24 h planning**, refit monthly. Plan with
   the interval, not the point: 80% intervals average 38 trips wide (49 in zones with over
   50 trips an hour).
2. **Do not buy external data feeds for this purpose.** The evidence says they add cost and no
   accuracy at these horizons.
3. **Treat holidays and low-volume zones separately.** Holidays are the weakest regular period
   (WAPE 14–19%); in zones under 10 trips an hour, most error is chance and no model reduced it.
4. **Do not cite the congestion-pricing number as an effect of the charge.** It is a correlation
   that fails the pre-registered tests for a causal claim.
5. **Validate before operational use.** The 2026 test is pending; the positioning results come
   from a simulator with assumed fleet size and costs, not from operations.

## Monitoring (Phase 6, replay of 2025)

Thresholds set on 2024 caught nothing systematic in 2025: most alert families stayed near or
under their budget of one false alert per 26 weeks. The serving check found no difference
between training and serving features. One of seven end-of-year quality gates failed:
interval coverage fell to 70.9% in the week between Christmas and New Year, which the holiday
regime does not cover. Trip-duration checks also alert every March and November, an artifact of
the daylight-saving change.

## Pending evidence

- **The single 2026 test (Phase 9).** Ten months the models have never seen will be scored once,
  after every choice is frozen. It answers whether accuracy and calibration held up, whether
  monthly retraining was worth it, and whether the positioning policy still helps. Results will
  be reported whatever they show.

## Risks

| Risk | Mitigation in place |
|---|---|
| Results look better than they are because the same data chose and scored the model | 2026 held out behind a hash-checked freeze; Bonferroni and Holm corrections everywhere a choice is made |
| Demand shifts (policy, market) | Monthly refits; drift and coverage monitors with calibrated false-alert rates |
| Unserved demand is invisible in the data | Stated everywhere; minimum service levels for low-volume zones in the simulator |
| Numbers in documents drift from results | Tests compare documented numbers with result files; [provenance.md](provenance.md) is generated |

Related: [policy_report.md](policy_report.md) (congestion pricing),
[decision_memo.md](decision_memo.md) (simulated positioning, original study),
[model_cards/](model_cards/), [assumptions.md](assumptions.md).
