# Adversarial audit (2026-12-07)

This audit was done the way a skeptical hiring panel would do it: a principal data scientist, a
staff ML engineer, a statistics researcher and a product science lead. It started from the code
and the generated artifacts, not from the README. Findings are ranked by severity, and each says
whether it was **fixed** in this pass or is still **open**.

## How it was checked

- **Tests.** The offline suite was run: 180 passed, 1 network test deselected. ruff and
  `mypy --strict` are clean (docs/verification_report.md).
- **Code reviewed.** Every feature lag, every fold boundary, the bootstrap, the interval
  methods, the optimizer inputs and the simulator.
- **Headline result reproduced independently.** Seasonal-naive MAE on the 2025 test was
  recomputed straight from `data/gold/study/panel.parquet` with pandas, without the project's
  feature code: 18.187 against the pipeline's 18.173. The gap is the pipeline's documented
  fallback for missing lags (`baselines.with_fallback`). Row counts match: 2,303,354 per horizon.
- **Report numbers traced.** 30+ numbers in docs/research_report.md were re-derived from the
  generated CSVs: horizons, segments, boroughs, stress periods, MASE, hierarchy, ablation, SHAP,
  log score. Two mismatches were found and are listed below.
- **Run history.** MLflow (`data/mlflow/mlflow.db`) was queried: one `final_*` run per model.
- **Raw data.** All 715,550,152 raw rows were scanned for license values.

## Findings

### Critical

None found. No temporal leakage, no test-set reuse, no fabricated results.

### High

**H1. The forecast setup assumes real-time data that the public source does not provide (fixed:
disclosed).**
- `src/metropulse/features.py:89-137` builds every feature from panel values up to the origin
  hour (`y_origin`, rolling means, `wait_p50_origin`).
- TLC publishes the trip files monthly, after a delay. The results are therefore valid only for
  an operator with its own live completed-trip feed.
- This was nowhere stated. A reader could think a public-data forecaster achieves 10.3% WAPE.
- **Fix:** stated in docs/data_limitations.md ("When the data is available"), docs/research_report.md
  (Design) and the README (methodology and limitations).
- **Open research item:** a public-data-only forecaster to measure the gap.

**H2. Dozens of bootstrap intervals read without a multiple-comparison correction (fixed).**
- `src/metropulse/evaluation.py:140` (`compare`) produced 76 rows on the final test, each read at
  95% on its own.
- **Fix:**
  - `compare(..., family_alpha=...)` now also returns a Bonferroni simultaneous interval from
    the same resamples, and refuses a resample count too small to resolve the tail.
  - `research.comparison_table` (`src/metropulse/research.py:289`) treats the 19 all-horizon
    comparisons as the headline family, with 15,200 resamples.
  - The tables were rebuilt from cached predictions (`research --stage compare`): no refit, no
    second look at 2025. ADR-0008 records the amendment.
- **Effect:** one conclusion changed. The count GLMs' advantage over the 4-week median is no
  longer significant (simultaneous interval 0.904-1.008). The quarterly-refit gain is
  borderline (upper bound 0.9997).

**H3. No version history: results could not be tied to code (fixed, partly).**
- The repository had no commits, so every run record carried `"commit": null`
  (`metropulse.ops.git_commit`).
- **Fix.**
  - Initial commit `d203623`.
  - Run metadata is now taken when a step starts (`8b97948`). Generated reports are committed,
    so taking it at the end marked every run dirty.
  - The study's `run.json` now records metadata per stage (`69bc3d8`). A single record let a
    partial re-run claim its commit for the final test.
  - The comparison, persistence and report stages were re-run at `f87cced` (`dirty: false`).
    Their tables were byte-identical.
  - The full benchmarks were re-run at `6b955ff` (`dirty: false`).
- **Still `commit: null`:** the original tuning, CV, ablation, final-test, reliability and
  fleet records.
- **Follow-up (2026-12-08): resolved for the forecasting results.** `metropulse reproduce`
  re-ran tune, cv and final from a clean tree at `b79a298`. The tuned hyperparameters and all 33
  result tables are identical (`reports/generated/reproduction/b79a298/`). Re-scoring 2025 with an
  unchanged recipe selects nothing (ADR-0012). Ablation, reliability and the single-window fleet
  study were not re-run; the fleet windows reproduce the original October results exactly.

### Medium

**M1. Numbers in the docs that the artifacts did not support (fixed).**
- docs/research_report.md gave fit times of "LightGBM tuned 84-126 s, default 41-51 s".
  `cv_timings.csv` and `final_timings.csv` show 84-138 s and 41-53 s. Corrected.
- docs/decision_memo.md said proportional allocation is "-0.66 points" vs the point LP;
  `policy_intervals.csv` gives -0.635. Corrected to -0.64.
- `app/views/optimizer.py` said "Scenario LP takes about 20 s per simulated day; the others
  about 2-4 s". Measured: 10-18 s and ~1.5 s. Corrected.
- The README said the pilot warehouse was built "on a laptop"; the machine is a desktop
  (i5-13400F). The README was rewritten.

**M2. Coverage biases undocumented, and a stale placeholder sentence (fixed).**
- docs/data_limitations.md still said "Schema facts below are to be re-checked … in Phase 1",
  and did not mention:
  - only two companies are covered (Uber 73%, Lyft 27%, checked on all raw rows);
  - the borough skew (Manhattan 38.8%, Staten Island 1.5%);
  - Newark (EWR) is effectively not a pickup zone (56 trips in three years);
  - pooled metrics are dominated by high-volume zones.
- Rewritten with measured figures.

**M3. Profiles that implied a scale-out path that does not exist (fixed: removed).**
- `configs/profiles/large.yaml` duplicated `study`'s months on the same engine. Its history (a
  promised PySpark path) made it read as a scale tier. `laptop` was never run.
- Both removed from `src/metropulse/config.py` and the docs. ADR-0002 and ADR-0011 record it.

**M4. The optimizer does not use the study's forecasting model (open: disclosed design limit).**
- `src/metropulse/decision.py:47` uses the 4-week median as the point forecast. The scenarios
  (`decision.py:71`) rescale it with whole-city error ratios from the 8 weeks before evaluation.
- The finding that the uncertainty-aware LP brings no gain is conditional on that forecast and
  that scenario generator. It is not a general statement about stochastic optimization.
- The simulated fleet is sized for the mean hour (`decision.py:64`), so ~27% unmet demand is a
  consequence of that assumption, not a finding. docs/optimization.md and the memo say so; the
  README now repeats it.

**M5. Narrow evaluation windows for the secondary studies (open: disclosed).**
- The reliability run tests three winter months (Dec 2024-Feb 2025) after one calibration month.
- The fleet study covers 14 October days.
- Results for both may not transfer to other seasons.

### Low

- **L1.** `GET /forecasts` took p50 89 ms, about 10× the other reads, because no row group of
  the forecast file could be skipped. **Fixed** by a file layout (`serving.write_forecasts`):
  ~3.5× faster, measured same-session (docs/benchmarks.md, performance ledger).
- **L2.** The hyperparameter search is 8 random trials, and several hit the 1,000-round cap.
  Disclosed; the tuned model may be under-trained, which biases against it, not for it.
- **L3.** The `study` band over-covers in zones under 1 trip/h (86.1%). Now reported in the README.
- **L4.** The Docker image and the CI workflow have never executed. Disclosed everywhere they
  appear.
- **L5.** The benchmark's ingest row total included the 265 zone-lookup rows. Script fixed; the
  raw output is explained in docs/benchmarks.md.
- **L6 (not a defect).** The dashboard total (715,323,195) is below the README's 715,550,152.
  The difference is the 30,719 rejected trips plus 196,238 trips in the three DST fall-back hours,
  which the panel excludes. The dashboard tooltip says so.

## Checked and found sound

| Risk | Evidence |
|---|---|
| Feature leakage | `features.py:107-122`: every lag is `y.shift(k)` with `k >= 0` relative to the origin. The target is `y.shift(-h)`. Same-hour-last-week is `shift(168 - h)`, i.e. target − 168 h ≤ origin |
| Split leakage | `evaluation.py:31-37`: training targets < origin ≤ test targets. `dev_folds` raises if a development fold reaches 2025 (`evaluation.py:54`) |
| Training-only statistics | Volume segments and the MASE scale come from each fold's training rows (`research.run_fold`); CQR offsets from the calibration split only (`reliability.py:123`) |
| Model-selection bias | Tuning folds (2024-02/04/06) and selection folds (2024-08/10/12) are disjoint; 2025 was scored once (one MLflow run per final model). Untracked runs cannot be ruled out by MLflow alone |
| Weak baselines | Besides seasonal naive and the 4-week median, two count GLMs and a persistence check (`research.persistence_check`, MAE 20.5 / 62.6 / 25.4 vs 18.2). Persistence is weaker, so the baseline set is not a strawman |
| Misleading metrics | WAPE is reported by volume segment, borough and zone, not only pooled. MASE is median per zone, with undefined zones counted |
| Simulated vs observed | Separate paths (`reports/generated/actual/` vs `…/synthetic/`), a provenance field on every API response, a badge on every app panel, MLflow tag `provenance=simulated` |
| Optimizer leakage | Scenario errors come from 8 weeks before the evaluation window (`decision.py:52-56`). The oracle is labeled as a hindsight benchmark |
| Fabrication | No placeholder metrics in code or results. Every README number was traced to a generated CSV or JSON in this audit |

## Verdict against early-career data scientist expectations

| Dimension | Assessment |
|---|---|
| Problem framing | **Strong.** It says what public data can and cannot answer (censoring, no supply, now feature availability) before modeling |
| Evaluation design | **Strong for the level.** Rolling origin with disjoint tuning and selection folds, a held-out year scored once, dependence-aware bootstrap, and now a multiple-comparison correction. Fold and day dependence is handled more carefully than in most portfolio projects |
| Modeling depth | **Adequate.** LightGBM plus count GLMs is a sensible ladder. Not attempted: deep or global sequence models, hierarchical reconciliation (MinT), probabilistic scoring of the main model on `study` |
| Uncertainty | **Good.** Interval coverage is measured, where it fails is reported, and no conformal guarantee is claimed |
| Decision science | **Competent but thin as evidence.** The LP formulation and the common-random-numbers design are sound. The economic conclusions are bounded by an assumed fleet and the 4-week-median forecast |
| Engineering | **Above expectations, possibly more than the questions need.** Contracts, atomic writes, CI, scans and benchmarks are real and tested. The API, app, Docker and MLflow add maintenance surface without adding to the science |
| Honesty | **Strong after fixes.** The mismatches found were small and in prose, not in the computed results |
| Main gaps a panel would press on | Most results predate the first commit (H3). The forecasts assume operator data (H1). The optimizer ignores the best model (M4). One test year |

In short, the statistical work is the project's strength, and it would hold up in interviews.
The weakest points are the distance between the forecasting study and the decision layer, and
the absence of a public-data-feasible forecaster. Neither is hidden.
