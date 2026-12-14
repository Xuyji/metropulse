# ADR-0017: Phase 5 forecast-driven fleet allocation: pre-registered simulation plan

- Status: accepted (pre-registered 2026-12-10, before any Phase 5 simulation ran)
- Builds on: ADR-0009 (hourly LP + fluid simulator), ADR-0016 (2025 out-of-sample point and
  quantile forecasts), ADR-0013 (single holdout)

> **Everything in Phase 5 is SIMULATED.** Supply, costs and capacities are assumptions;
> demand is historical completed trips. Differences between policies are what-if comparisons
> inside this model, never observed business impact (ADR-0006, docs/optimization.md).

## Context
The ADR-0009 simulator plans one hour at a time from a 4-week median forecast. Phases 1 and 4
produced monthly-refitted LightGBM point and quantile forecasts for every hour of 2025, out of
sample. The question: do better forecasts, uncertainty, robustness or lookahead give better
*simulated* operations, and at what cost in runtime?

## What is kept
`fleet.py`, `decision.py` and their study results are unchanged (historical benchmark). Phase 5
reuses the simulator `fleet.simulate_day` (fluid vehicles, OD flows, conservation asserted every
hour), `fleet.solve_target` for the static policy and `decision.day_metrics`.

## New optimizer
One LP builder in matrix form, solved by HiGHS (`scipy.optimize.linprog`), covering every
forecast-driven policy. Indices: scenario s = 1..S, period h = 0..H−1 (hours), zone j, arc a.

```
min  Σ_h [ Σ_s π_s u (D_shj − q_shj) + w Σ_a m_a r_sha ] + v Σ_hj e_hj  (+ risk term)
s.t. Σ_{a out of i} r_sha ≤ x_shi                               vehicles available
     k_shj = c (x_shj − out_shj + Σ_{a into j} r_sha (1 − m_a/60))  capacity
     x_sh,j − out + in ≤ max(cap_j, x_0j)  (h = 0);  in ≤ cap_j  (h ≥ 1)  staging
     q_shj ≤ k_shj,  0 ≤ q_shj ≤ D_shj                          service
     k_shj + e_hj ≥ ρ f_hj  (low-volume zones)                    service requirement (soft)
     x_s,h+1,j = x_shj − out + in − q_shj/c + Σ_i (q_shi/c) P̃_hod(i→j)   vehicle conservation
     r_s0a = r_0a for every s                                     non-anticipativity
```
x_s0 is the current state. Only the first-hour moves are applied; the plan is re-solved every
hour (rolling horizon). P̃ is the OD flow sparsified for the planning model: per origin, the
largest destinations covering 95% of the mass, renormalised. The simulator uses the full flow.
Risk term: CVaR_α of the per-scenario cost L_s (Rockafellar–Uryasev: η + Σ_s π_s z_s/(1−α),
z_s ≥ L_s − η), or the worst case max_s L_s. With S = H = 1 this is the ADR-0009 LP; a test
checks the two solvers give the same objective.

## Policies (all on identical days, demand, start state and scenario draws)
| Id | Forecast / uncertainty | Optimizer |
|---|---|---|
| `static_historical` | calibration-window demand shares | target tracking (ADR-0009) |
| `seasonal_naive` | y(t − 168 h) | LP, S = H = 1 |
| `median_4wk` | median of the same hour in the 4 previous weeks | LP, S = H = 1 |
| `lgb_point` | LightGBM point forecast (freshest admissible, below) | LP, S = H = 1 |
| `lgb_stochastic` | LightGBM quantile scenarios, S = 30 | two-stage SAA, H = 1 (risk-neutral) |
| `lgb_robust_box` | recalibrated LightGBM 90% quantile | LP, S = H = 1 (box robust: unmet is increasing in demand, so the box worst case is its upper end) |
| `lgb_robust_minimax` | the 30 scenarios | min max_s L_s, H = 1 |
| `lgb_cvar` | the 30 scenarios | mean + λ CVaR_0.9, λ = 1, H = 1 (risk-sensitive) |
| `lgb_point_mp` | LightGBM point forecasts, 3 hours | multi-period LP, H = 3 |
| `lgb_stochastic_mp` | 10 scenario paths × 3 hours | multi-period two-stage SAA, H = 3 |
| `oracle_hindsight` | realised demand | LP, S = H = 1 — **hindsight benchmark, not a policy** |
| `oracle_hindsight_mp` | realised demand, 3 hours | multi-period LP — **hindsight benchmark** |

**Freshest admissible forecast.** The plan for hour t is made at the start of t, after hour
t − 1 is observed (origin t − 1). Phase 4 forecast horizons 1, 6 and 24 h. For hour t + k the
policy uses the forecast with the smallest horizon h ≥ k + 1: h = 1 for k = 0, h = 6 for
k = 1..5, h = 24 for k = 6..23. Every forecast used was issued at or before t − 1.

**LightGBM scenarios (empirical copula).** Each zone's 7 quantiles define a monotone
piecewise-linear quantile function, extended linearly beyond 0.025 and 0.975 and floored at 0.
In the 4 calibration weeks before the window, each realised count is mapped to its
generalised PIT under the forecast of its horizon. A scenario for decision hour t draws one
calibration hour with the same hour of day and day type (seeded by t: common random numbers),
takes that hour's PIT vector, and those of the following hours for k ≥ 1, and maps them through
the current quantile functions. This keeps cross-zone and across-hour dependence and corrects
the raw quantiles' calibration empirically. The box policy's "recalibrated 90% quantile" maps
the calibration PITs' empirical 0.9 quantile (per horizon) through the quantile function.

## Evaluation
- **Windows (2025, development, out-of-sample forecasts):** winter / congestion-pricing launch
  2025-01-06 (14 d), late winter 2025-02-10 (14), spring 2025-04-07 (14), summer 2025-07-07
  (14), fall 2025-10-06 (14), Thanksgiving 2025-11-24 (7), year end 2025-12-22 (9, so the 24 h
  lookahead stays in 2025). 86 days. OD flows and travel times: 2024-10..12. Calibration: the 4
  weeks before each window.
- **Day labels:** weekday / weekend / holiday (± 1 day), and demand tercile (ADR-0009 code).
- **Metrics per day:** unmet rate, total simulated cost (u × unmet + repositioning cost:
  **primary**), repositioning cost and vehicles, utilisation, minimum-service violations,
  staging-capacity violations, non-optimal solves, borough service rates, their spread
  (disparity), low-volume zone service rate, solver seconds per planned hour (mean and max,
  LP build included), and the
  MAE of the first-hour forecast each policy used.
- **Paired statistics:** differences on the same days. 95% intervals by cluster bootstrap with
  window × ISO week as the cluster (days within a week are dependent), 9,999 draws. p-values by
  cluster sign-flip randomisation, Holm-adjusted over the primary hypotheses below.
- **Primary hypotheses (total cost):** H1 lgb_point vs median_4wk; H2 seasonal_naive vs
  median_4wk; H3 lgb_stochastic vs lgb_point; H4 lgb_robust_box vs lgb_point; H5 lgb_cvar vs
  lgb_stochastic; H6 lgb_point_mp vs lgb_point; H7 lgb_stochastic_mp vs lgb_stochastic.
- **Accuracy vs operations:** the forecast ladder (seasonal naive, 4-week median, LightGBM,
  realised demand) plotted as MAE against total cost; within days, the correlation between the
  LightGBM−median MAE difference and the cost difference, with a cluster bootstrap interval.
- **Stress:** results by window, day type and demand tercile. Demand shocks unknown to every
  policy except the oracles, on the first 7 days of the winter, summer and year-end windows:
  citywide × 1.2, citywide × 0.8, Manhattan × 1.3, airports (zones 1, 132, 138) × 1.5.
- **Sensitivity (same 21 days):** fleet × {0.75, 1.25}, repositioning cost {0.1, 2.0},
  minimum service ρ {0, 0.8}, lookahead H {2, 6}, scenarios S {10, 60}.
- **Pareto frontiers (same 21 days):** planning weight on repositioning w ∈ {0.1, 0.25, 0.5, 1,
  2, 4} (unmet vs repositioning cost); CVaR λ ∈ {0, 0.5, 1, 2, 4} (mean vs 95th-percentile
  hourly unmet); ρ ∈ {0, 0.25, 0.5, 0.8} (unmet vs low-volume service rate). Non-dominated
  points are marked.

## Decision rule (for the holdout)
Among non-oracle policies with a mean solve time below 60 s per hour, the one with the lowest
paired daily cost difference against `lgb_point` is adopted if that difference's interval lies
below zero; otherwise `lgb_point` is adopted (simpler). Paired differences, not raw means,
because one policy covers fewer days (amendment 1). The oracle is never adopted.

## Holdout (ADR-0013 amendment 6)
Phase 5 adds no choice that depends on 2026. After the single holdout is scored (user
go-ahead), the policies are simulated on 2026 windows with the holdout's forecasts as an
extension, reported separately; the 2026 run needs the holdout's point and quantile
predictions to be saved.

## Consequences
- Fluid vehicles, completed-trip demand and assumed costs remain (docs/optimization.md); a
  policy ranking may change under other assumptions, which the sensitivity grid probes.
- The multi-period planner uses a sparsified flow and soft staging for later hours; the
  simulator applies only the first hour, with the exact flow and the hard constraints.

## Amendments made before any Phase 5 simulation result existed (2026-12-10)
1. **Stochastic multi-period planning is limited by computation.** Timed on the 263-zone
   network: the 10-scenario, 3-hour LP with repositioning in every scenario-hour (194,044
   variables, 1.43 M non-zeros) took 139 s per planned hour with dual simplex and 145 s with
   the interior-point method, which is about 80 hours for the base run alone. `lgb_stochastic_mp`
   therefore (a) fixes later-hour repositioning at zero in each scenario (vehicles still serve
   and move with trips; first-hour moves are free): 23 s per planned hour; and (b) runs on the
   21 stress days only, compared with the other policies on those same days. H and S
   sensitivity covers the deterministic multi-period and single-period scenario policies only.
   The deterministic 3-hour LP takes about 2 s and the 30-scenario single-hour LP about 0.4 s.
2. **The holdout's panel is never loaded.** The simulation cuts the panel at `research.dev_end`.
3. **Cached simulations carry a fingerprint** (code review, 2026-12-10). Each (experiment,
   window) result is reused only if its experiment settings, policies, window, `optimization:`
   block, input files (panel, OD flows, Phase 4 forecasts by size and modification time) and
   the optimizer and simulator code are unchanged; otherwise it is rerun, and the analysis
   refuses stale results. A missing forecast for a zone with data stops the run instead of
   counting as zero expected trips.

## Amendment made before any extended-profile simulation existed (2026-12-12, Phase 10 audit)
4. **The adopted policy is tested at the Bonferroni level.** The decision rule picks the
   cheapest of K eligible policies after seeing their paired costs. Testing that winner with an
   unadjusted 95% interval makes adoption much more likely than 5% when no policy is better.
   The winner is now adopted only if its interval lies below zero *and* its sign-flip p-value is
   at most 0.05 / K. With 9,999 draws, the smallest p-value (1/10,000) clears the level for
   any K here.

## Amendment after the results (2026-12-13, code review and independent check)
5. **Sign-flip p-values are exact.** G clusters (window × ISO week) have 2^G sign patterns, so no
   p below 2/2^G is possible; sampled flips could report one, and amendment 4's "1/10,000" ignores
   this floor. With 13 clusters the floor is 2/8,192 ≈ 0.00024, still below 0.05/K. All patterns
   are now enumerated when 2^G is at most the number of draws, each result carries its floor, and
   the comparison tolerance is relative to the costs. Intervals and the rule are unchanged.
