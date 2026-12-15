# Status, gap analysis and roadmap (2026-12-13)

What exists, what does not, and what to do next, ranked. Supersedes the status section of
[roadmap.md](roadmap.md), which is kept as the original project plan. Labels:
**completed** (built, tested, run on real data), **partial** (built and tested; the real-data
run or part of the scope is missing), **failed** (tried; did not work, kept and reported),
**untested** (exists, never exercised), **not built**.

## 1. Inventory by capability

### Data engineering

| Capability | Status | Evidence |
|---|---|---|
| Ingest with size and SHA-256 checks, schema contract, manifest | Completed | `ingest.py`; 46 TLC files (2023-01..2026-10) |
| DuckDB warehouse: reject and flag accounting, zone × hour panel, DST handling | Completed | `warehouse_run.json`: 715,550,152 records, 30,719 rejected |
| Incremental per-month builds, order-insensitive fingerprints | Completed | ADR-0019; `test_incremental.py` |
| Point-in-time feature validation | Completed | 12 cuts, 19,617,696 origins, 0 mismatches (`pit_validation.csv`) |
| Lineage registry and provenance page, both generated | Completed | `docs/lineage.md`, `docs/provenance.md` |
| Phase 7 benchmarks (DuckDB profiling, layout, pushdown, PySpark local mode) | Completed | 63/63 cases on an idle machine; [benchmarks.md](benchmarks.md). E10 LightGBM-by-size cases not implemented |
| dbt | Not built | Dropped in ADR-0007; DuckDB SQL covers the need |

### Statistics, forecasting and machine learning

| Capability | Status | Evidence |
|---|---|---|
| Baselines, tuned LightGBM, 2025 test scored once | Completed | WAPE 10.3%, 0.670× seasonal naive (research report Part I) |
| Reproduction from a clean commit | Completed | 33/33 tables identical at `b79a298` |
| Model families, graph features, ensembles, reconciliation (Phase 1) | Completed | `lgb_flow` adopted, 0.992 [0.985, 0.998]; 9 of 10 others failed the rule, `lgb_knn` passed but was second |
| Low-volume fixes, count GLMs, MinT, weather and 7 other data sources | **Failed** (reported) | Research report Parts I–II; nothing adopted |
| Retraining cadence | Completed | Monthly adopted (0.991 [0.981, 0.999]) |
| Conformal intervals, 8 methods (Phase 4) | Completed | `regime`: 80.3% coverage, WIS 0.908× static |
| Anomaly flags with planted-anomaly validation | Completed | 0.65% ordinary flag rate vs 1% nominal |
| Unseen 2026 evaluation (Phase 9) | Completed | Scored once: skill 0.993 [0.919, 1.071] of 2025, coverage 79.4%, monthly refits no better than static; two incidents recorded (an interrupted run, a p-value correction) |

### Causal inference

| Capability | Status | Evidence |
|---|---|---|
| DiD with wild cluster bootstrap, event study, placebos, sensitivity, synthetic control, DR-DiD, ITS | Completed | Phase 3: −14.3%, labelled an association (3 of 5 conditions fail) |
| Reproducible inference (exact medians, order-independent bootstrap) | Completed | ADR-0015 amendments 9–10; rerun in progress |
| Extension to 2026 | Completed | Separate study to October 2026: −18.7%, same 3 of 5 conditions fail; the gap kept widening (−11.5% from 2025 to 2026) |

### Operations research (SIMULATED)

| Capability | Status | Evidence |
|---|---|---|
| Single-period LPs, scenario LP, oracle, sensitivity (original study) | Completed | 7 windows, 91 days |
| Rolling-horizon, two-stage stochastic, CVaR, minimax (Phase 5) | Completed | 82/82 tasks, 86 days; multi-period LP adopted (−37,034/day vs single-period, p 0.0002); stochastic, CVaR and robust planners did not help |
| 2026 policy replay | Completed | 5 windows, 70 days; adopted planner 9.7% cheaper than static, Holm p 0.0078 after correction |

### ML reliability

| Capability | Status | Evidence |
|---|---|---|
| Drift statistics, GEV thresholds, CUSUM, change points, slice tests (Phase 6) | Completed | 2025 alert rates 0–7.8% per family; skew 0 (after a real-data bug fix) |
| Model registry, champion–challenger, rollback, quality gates | Completed | `lgb_flow` beats the incumbent (0.991); 6 of 7 gates pass; year-end interval coverage fails |
| Monitor replay on 2026 | Completed | Alerts only between 5 January and the week of 9 March |

### Product analytics

| Capability | Status | Evidence |
|---|---|---|
| Service-level metrics: pickup wait quantiles by zone, hour, company | Partial | Wait quantiles in the panel and a 7.1 M-trip sample; shown in the app; no study with uncertainty |
| Market share, trip volume by borough | Completed (descriptive) | App, dataset card |
| Funnels, conversion, retention | Not possible | No request, rider or app-event data in the public files |

### Presentation and delivery

| Capability | Status | Evidence |
|---|---|---|
| FastAPI read API with provenance | Completed | `test_api.py` |
| Streamlit app, 8 pages | Completed | Headless page tests; renders from committed Phase 1–3 results |
| Static site on GitHub Pages | Partial | Live and working, but an older build until the next push |
| Docker image | **Untested** locally | No Docker on this machine; CI built it on the last pushed commit |
| CI on current code | **Untested** | 56 commits not pushed; local lint, types and tests pass |
| Portfolio documents | Completed for current results | README, executive, technical, policy, dataset, math, assumptions, model cards; |
| Screenshots | Partial | 6 pages current; ML Observability after Phase 6 |
| Versioned release | Not done | Needs a push and the owner's decision on timing |

## 2. Gaps, ranked

Scores 1–3 (3 = high). Priority weighs scientific value and recruiter relevance against
computational cost and complexity.

| # | Gap | Science | Recruiter | Compute cost | Complexity | Priority |
|---|---|---|---|---|---|---|
| 1 | Finish Phase 5 simulations and analysis | 3 | 3 | 3 (hours) | 1 (built) | **Done** |
| 2 | Run Phase 6 monitoring and lifecycle on real data | 3 | 3 | 2 | 1 | **Done** |
| 3 | Freeze, then the single 2026 scoring and Phase 9 analyses | 3 | 3 | 2 | 1 | **Done** |
| 4 | Policy report and provenance after the Phase 3 rerun | 2 | 3 | 1 | 1 | **Done** |
| 5 | Push: CI, Docker build, public site on current code | 2 | 3 | 1 | 1 | **P1** (gated on the owner) |
| 6 | Phase 7 benchmarks on an idle machine | 2 | 3 | 1 | 1 | **Done** (harness bug fixed first, `987fcf5`) |
| 7 | Remaining screenshots | 1 | 3 | 1 | 1 | **Done** |
| 8 | Phase 1 interval sensitivity (few bootstrap blocks) from cached predictions | 3 | 1 | 1 | 2 | **Done**: decision robust at 7, 14 and 28-day blocks |
| 9 | Service-level analytics study (wait times with uncertainty) | 2 | 2 | 1 | 2 | P3 |
| 10 | Keys for the remaining resume caches | 2 | 1 | 1 | 1 | Partial: the development feature frame is keyed; Phase 1 selection and Phase 4 prediction caches are not |
| 11 | End-to-end test of the full Phase 6 monitor run | 2 | 1 | 1 | 2 | P3 |
| 12 | Phase 3 report: state the control-zone volume filter | 1 | 1 | 1 | 1 | **Done** (policy_report.md, dataset.md) |
| 13 | Pin the Jekyll workflow's actions to SHAs | 1 | 1 | 1 | 1 | **Done**, tested |

Not pursued: dbt (DuckDB SQL suffices, ADR-0007); cloud deployment (out of scope); deep sequence
models (no gap in the results they would plausibly close, ADR-0013); new dependencies.

## 3. Acceptance criteria

| # | Done when |
|---|---|
| 1 | 82/82 simulation tasks current; `phase5_summary.json` written with the Bonferroni rule; report generated; results committed with `code_dirty: false` |
| 2 | `phase6_monitor.json`, lifecycle and gate outputs written; 2025 alert rates reported against the 1/26 budget; committed |
| 3 | `phase9 freeze` succeeds on a clean tree; holdout runs once; `phase9_summary.json` has all four questions with Holm p-values; report lists inconclusive and failed analyses |
| 4 | `docs/policy_report.md` numbers match `phase3_results.json` (tested); `docs/provenance.md` current (tested) |
| 5 | GitHub Actions `ci` green on the pushed head, including the `image` job; live site shows the current build |
| 6 | `docs/benchmarks.md` Phase 7 tables from a `results.json` with the environment recorded, idle machine noted |
| 7 | Every app page has a current screenshot showing real data, no error banners |
| 8 | Phase 1 comparisons recomputed with fold-level resampling; the adoption decision reported as robust or not |
| 9 | Wait-time quantiles by borough, hour and company with bootstrap intervals, in the app and a doc; no causal language |
| 10 | Each resume cache records a key and rebuilds when inputs change; tested |
| 11 | A synthetic end-to-end `run_monitor` test |
| 12 | The report states the filter and its effect (4 of 191 controls, 0.005% of trips) |
| 13 | Every action in every workflow pinned to a commit SHA |

## 4. Roadmap

1. **Now (machine busy):** finish the Phase 3 rerun → policy report, provenance (4). Write-only
   work meanwhile: 12, 10, 11, 13.
2. **When Phase 5 finishes:** Phase 5 analysis (1), then Phase 6 (2).
3. **With the machine idle:** Phase 7 benchmarks (6), screenshots (7), Phase 1 sensitivity (8).
4. **Freeze and the single 2026 scoring** (3): done.
5. **Phase 9 analyses and the Phase 3 and 6 extensions to 2026:** done.
6. **On the owner's decision:** push (5) and a versioned release.
7. **Optional:** service-level analytics (9).

Every step ends with its tests and lint passing and its outputs committed.
