# Hypothetical fleet allocation: formulation, assumptions, limits

> **Everything in this layer is a SIMULATED scenario.** The public HVFHV data has no driver
> supply, no rejected or abandoned requests, and no vehicle trajectories. Supply, costs and
> capacities below are assumptions; demand is historical *completed* trips (a lower bound on true
> demand). Results are what-if comparisons between policies inside this model. They are not
> estimates of real NYC wait times, real costs or savings, or causal effects of any intervention.
> Outputs live under `reports/generated/synthetic/` (ADR-0006).

Code: `od.py` (historical aggregates), `fleet.py` (LPs, policies, simulator), `decision.py`
(experiments, intervals), `fleet_report.py` (figures, tables). Run: `metropulse --profile study fleet`.

## Inputs derived from real data (all before the evaluation window)

| Input | Derivation |
|---|---|
| OD flow P(dest \| origin, hour of day) | trip counts by (PU zone, DO zone, hour) over `od_months` (2024-07..09: 55,049,189 trips) |
| Travel minutes t_ij | median `trip_time` per zone pair with >= `min_pair_trips` trips; else the median of observed pair medians between the two boroughs |
| Trips per vehicle-hour c | 60 / (mean trip minutes + mean pickup wait minutes) = 60 / (19.42 + 4.61) = 2.50 |
| Point forecast f_jt | median of the same wall-clock hour in each of the 4 previous weeks (no training) |
| Forecast scenarios | f scaled by whole-city error vectors (y+1)/(f+1) from calibration hours with the same hour of day and day type, 8 weeks before evaluation, so cross-zone correlation is kept |
| Realized demand | historical completed trips per zone-hour on each evaluation day (x shock factor) |
| Static target | fleet x each zone's share of calibration-window demand |
| Low-volume zones | calibration mean < `low_volume_threshold` trips/hour |

## Assumptions (config `optimization:`, study profile)

Fleet N = `fleet_multiplier` x (mean citywide hourly demand in calibration / c), i.e. 1.0 = just
enough vehicles for an average hour at full utilization, so peaks are short of supply. Repositioning
arcs exist only for observed pairs with t_ij <= `max_reposition_minutes`; a repositioned vehicle
serves only the remaining (60 - t_ij) minutes of the hour. Costs are abstract units:
`reposition_cost_per_minute` per vehicle-minute, `unmet_penalty` per unserved trip. Staging cap per
zone = `zone_capacity_multiple` x the zone's peak calibration forecast / c.

## Allocation LP (point-forecast, uncertainty-aware, oracle)

Hourly, myopic (one-hour lookahead), solved with OR-Tools GLOP. x_i = vehicles in zone i at the
start of the hour; scenarios s = 1..S with demand D_sj and equal weight.

```
min   (u/S) sum_s sum_j (D_sj - q_sj) + w sum_a t_a r_a + v sum_j e_j
s.t.  sum_{a out of i} r_a <= x_i                                   (cannot move more than present)
      k_j = c ( x_j - out_j + sum_{a into j} r_a (1 - t_a/60) )      (conservation -> capacity)
      x_j - out_j + in_j <= max(cap_j, x_j)                          (zone staging capacity)
      q_sj <= k_j,   0 <= q_sj <= D_sj                               (serve at most capacity, demand)
      k_j + e_j >= rho f_j   for low-volume zones j                  (soft minimum service)
      r, e >= 0
```

- Point-forecast LP: S = 1, D = f. Uncertainty-aware LP: S = `scenarios` (sample average
  approximation of the expected unmet demand). **Oracle**: S = 1, D = realized demand. The oracle
  knows the future, so it is an unattainable hindsight benchmark, never a candidate policy. It is
  optimal for the hourly objective (unmet penalty + repositioning cost), not for every metric on its
  own, and it is myopic like the other LPs: e.g. at a repositioning cost of 2.0 the proportional
  heuristic leaves less demand unmet (34.1% vs 34.7%) while paying far more to reposition.
- v = `min_service_penalty` > u, so the solver meets minimum service unless no vehicle can reach
  the zone; any slack e > 0 is reported as a violation, never hidden.

## Heuristic policies (target-tracking LP)

```
min  w sum_a t_a r_a + u c sum_j d_j
s.t. sum_{a out of i} r_a <= x_i;   x_j - out_j + in_j + d_j >= target_j;   r, d >= 0
```
Static historical: target = N x calibration demand share (same every hour). Proportional:
target = N x f_jt / sum f_t. Shortfall is priced at the value of a vehicle-hour (u c), so moves
stay cost-aware but ignore where the marginal trip is.

## Simulator (fluid, one day = 24 hours, every policy from the same start)

Per hour: policy -> moves; capacity k; served = min(realized D, k); busy vehicles q/c move to
destinations by that hour's OD flow, idle vehicles stay. Total vehicles are conserved exactly and
asserted every hour. Metrics per day: unmet rate, utilization = served / (c N 24), repositioning
cost and vehicle count, minimum-service violations (zone-hours with k < rho f), borough service
rates and their spread (disparity), low-volume zone service rate, solver time.

## Common random numbers and intervals

Every policy in an experiment uses the same days, realized demand, scenario draws (seeded by the
hour, not the policy) and starting fleet. Days are the replication unit: means and paired
differences vs the point-forecast LP carry 95% bootstrap intervals over days. Days are not fully
independent (weekly pattern), so intervals are indicative.

## Sensitivity

One factor at a time around the base case, on the first `sensitivity_days` days: fleet multiplier,
repositioning cost, minimum-service ratio, demand shock (realized demand scaled; forecasts and
scenarios unchanged, so the shock is a surprise to every non-oracle policy).

## Known limitations

- Myopic hourly decisions; no multi-hour lookahead or repositioning that arrives next hour.
- Fluid (fractional) vehicles; no individual dispatch, matching radius, or driver behaviour.
- Demand is completed trips: unserved real demand is invisible, so true shortages are understated.
- Travel times are trip medians by pair, not deadhead times under congestion.
- The point forecast is a simple 4-week median; better forecasts (docs/research_report.md) would
  change absolute numbers.
