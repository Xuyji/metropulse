# ADR-0009: Simulated fleet allocation with hourly LPs and a fluid simulator

- Status: Accepted
- Date: 2026-12-06

## Context
The brief asks to turn uncertain forecasts into allocation recommendations. Public HVFHV data has
no supply side, so every outcome must be a labeled simulation, and comparisons must be fair
(identical demand, common random numbers) and cheap enough for sensitivity analysis.

## Decision
- **Optimizer:** OR-Tools GLOP linear programs, one per policy per simulated hour. 263 zones,
  ~8,100 repositioning arcs (observed pairs <= 20 min), 30 scenarios: ~16,500 variables,
  ~8,700 constraints; measured solve times in docs/benchmarks.md.
- **Model:** fluid (fractional vehicles), myopic one-hour lookahead, two-stage scenario LP for the
  uncertainty-aware policy; heuristics share a target-tracking LP so all policies pay the same
  repositioning costs.
- **Simulator:** vehicles that serve trips move by the historical hourly OD flow; idle vehicles
  stay; fleet size is conserved and asserted every hour.
- **Fairness:** all policies in an experiment share days, realized demand, scenario draws (seeded
  by hour) and starting distribution. Days are the replication unit for bootstrap intervals.
- **Oracle:** the same LP given realized demand, reported only as an unattainable hindsight benchmark for the simulation objective (not a bound on
  each metric separately).
- **Outputs:** `reports/generated/synthetic/<profile>/fleet/` with provenance `synthetic`.

## Consequences
Fast enough for one-factor sensitivity runs. Myopia and fluid vehicles limit realism (documented in
docs/optimization.md); a multi-period or integer model is a later option if the simple model shows
a decision-relevant gap.
