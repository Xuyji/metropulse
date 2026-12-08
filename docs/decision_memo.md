# Executive memo: hypothetical fleet allocation (SIMULATED)

> **Simulated scenarios only.** Public TLC data has no driver supply, rejected requests or vehicle
> paths. Fleet size, costs (abstract units) and capacities are assumptions; demand is historical
> completed trips. Nothing here is a real NYC wait-time reduction, saving, or causal effect.
> Source: `reports/generated/synthetic/study/fleet/`; formulation in docs/optimization.md.

**Setup.** 14 days (2024-10-07..20), 263 zones, 10,413 vehicles (enough for the mean hour),
hourly OR-Tools LPs, identical demand and scenario draws for every policy. Intervals: 95%
bootstrap over days; differences are paired vs the point-forecast LP. All 1,680 base solves optimal.

| Policy | Unmet demand | Repositioning cost / day | Low-volume zone service | Min-service violations / day |
|---|---|---|---|---|
| Static historical | 28.9% | 132,091 | 64.5% | 57.9 |
| Proportional to forecast | 26.6% | 186,580 | 63.3% | 25.9 |
| Point-forecast LP | 27.2% | 97,829 | 70.0% | 0 |
| Scenario LP (uncertainty-aware) | 27.2% | 90,214 | 67.0% | 0 |
| Oracle (hindsight benchmark, unattainable) | 25.5% | 99,550 | 82.1% | 0 |

## Findings
1. **Optimization beats static allocation:** the point LP leaves 1.7 points less demand unmet
   [1.3, 2.2] at 26% lower repositioning cost.
2. **Uncertainty-aware optimization did not reduce unmet demand** in the base case
   (-0.04 points [-0.11, +0.03]); it cut repositioning cost by 7.8% (-7,615 [-9,291, -6,074]) but
   served low-volume zones 3 points worse and needs ~5x solver time (17.9 vs 3.6 s/day).
   Its advantage depends on assumptions: better at cheap repositioning (cost 0.1: -0.64 points),
   worse at expensive repositioning (cost 2.0: +1.1 points) and with a 25% larger fleet (+0.5).
3. **Proportional allocation serves slightly more trips** than the point LP (-0.64 points
   [-0.98, -0.35]) but costs 1.9x as much to reposition and violates minimum service 26
   zone-hours per day.
4. **Minimum service is nearly free:** raising the low-volume ratio from 0 to 0.8 lifts their
   service from 69% to 77% (point LP) with no measurable change in total unmet demand.
5. **Fleet size dominates everything:** unmet demand moves from ~42% (0.75x) to ~16% (1.25x).
   The oracle, which knows demand in advance, is only 1.7 points better than the point LP.

## Update: seven seasonal windows (SIMULATED, 2026-12-08)
The same policies were re-run on 91 days in seven windows, fall 2024 to fall 2025
(`reports/generated/synthetic/study/fleet_windows/`). The October window above reproduces
exactly. Elsewhere:
- **Point LP vs static allocation.** The point LP's advantage holds in 5 of 7 windows (1.2-1.7
  points less unmet). Over Thanksgiving it is not significant. Over the year-end holidays it
  reverses: static allocation leaves 0.52 points less unmet (0.08-1.01), because the 4-week-median
  forecast misses holiday demand.
- **Scenario LP.** No effect over all 91 days (+0.02, -0.05 to +0.09). It helps a little over
  the holidays and hurts during the congestion-pricing launch (+0.50).
- **Sensitivity.** The minimum-service rule again costs no measurable unmet demand. The
  scenario LP helps only with cheap repositioning.

## Recommendation (for further study, not deployment)
Use the **point-forecast LP with minimum-service constraints** as the default policy in this
simulator outside holiday periods (over holidays, its forecast is the weak link; a static
allocation did as well or better): lowest objective among implementable policies in most settings, zero violations,
best low-volume service, cheap to solve. Treat the scenario LP as a cost-saving option only when
repositioning is cheap. Before any real use: obtain actual supply data, model multi-hour
repositioning, and validate against observed outcomes, none of which public data allows.
