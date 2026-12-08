# Verification report

## Final verification (2026-12-08)

Run on the development desktop, on the working tree at the end of the portfolio-readiness
round. The code under test was committed; only the documentation was uncommitted.

### Passed

| Check | How | Result |
|---|---|---|
| Lint, format | `ruff check .`, `ruff format --check .` | Clean; 102 files formatted |
| Types | `mypy` (strict; `src`, `tests`, `app`) | No issues in 63 files |
| Lockfile | `uv lock --check` | Consistent |
| Offline tests | `pytest -m "not network"` | 198 passed; line coverage 96% |
| Network test | `pytest -m network` (upstream TLC files reachable) | 1 passed |
| Dependency vulnerabilities | `pip-audit 2.9.0` on locked runtime dependencies | None known |
| Secrets | `detect-secrets 1.5.0` on every tracked file (hex-entropy detector off) | None |
| Workflows | `actionlint 1.7.7` on `ci.yml` and `pages.yml` | No errors |
| CI on GitHub | Actions run 47987651254 on commit `3f82faf` | `check`, `scan` and `image` all succeeded |
| Docker image | CI `image` job: `docker build`, then the container answers `/health` | Succeeded on GitHub's runner |
| Reproduction | `metropulse reproduce` at `b79a298` (clean tree), compared by the code at `c189a3e` | Tuned hyperparameters identical; 33/33 tables identical, max relative difference 0 |
| Leakage review | Code review of every feature (docs/research_report.md, "Feature availability"), tests that tamper with future values, a test that experiments cannot see 2025 | No leakage found; one availability assumption (operator live feed) is disclosed |
| Development experiments | `metropulse experiments` at `bc68cb0` (clean) | Ran; nothing adopted under the pre-registered rules; 2025 not used |
| Multi-window fleet study | `metropulse fleet --windows` at `5be3ab9` (clean) | Ran; the fall 2024 window reproduces the original study exactly |
| Dashboard | `metropulse site`; page opened in a browser and screenshotted | Renders: all sections, maps, zone explorer; no console errors |
| Review fixes | Four findings (reproduction check, an unsupported sentence, script-tag escaping, dirty-build footer) | Fixed; a mutation probe confirmed each test fails without its fix |

### Failed, or fixed in this round
- **The reproduction check excused whole timing tables,** hiding real changes in tuning MAE or
  boosting rounds (probed). It now excludes only wall-clock columns, and the real reproduction
  was re-compared with the fixed check.
- **Dashboard text asserted a conclusion before the data was in.** It is now computed from the
  results.
- **Zone names could close the page's data script.** They are now escaped and tested.
- **Docs said "12 monthly folds, 10 months"** for the interval experiment. The true counts are 13
  folds and 11 evaluated months. Corrected in the code docstring, the dashboard and ADR-0012.
- **Hand-written captions about results** (the simulation summary) were replaced by captions
  computed from the result files.

### Untested
- **GitHub Pages deployment.** `pages.yml` passes actionlint but has never run, and Pages must
  first be enabled in the repository settings.
- **CI on the commits made after `3f82faf`:** this round's work has not been pushed.
- **Docker on the development machine:** not installed; only CI's build exists.
- **Timings from this round:** the reproduction and the fleet study ran concurrently on a
  machine that slept part of the time, so their wall-clock durations (14.4 h and 15.2 h) say
  nothing about the code. The clean-machine benchmarks are in docs/benchmarks.md.

### Known limitations
See README, "Limitations". The most important: completed trips only; features assume an
operator's live feed; one test year, now a historical benchmark; the simulated fleet rests on
assumed supply and a 4-week-median forecast that fails on holidays.

## Earlier verification (2026-12-07)

What was checked at the end of the production-readiness and audit passes, how it was checked,
and what was not. Commands were run on the development desktop (docs/benchmarks.md,
Environment). The checks below ran on the working tree before the first commit. The
benchmarks and the regenerated comparison tables were later re-run at commits `6b955ff` and
`f87cced`, on a clean tree.

### Passed

| Check | Command | Result |
|---|---|---|
| Lint | `uv run ruff check .` | All checks passed |
| Format | `uv run ruff format --check .` | 94 files already formatted |
| Types | `uv run mypy` (strict; `src`, `tests`, `app`) | No issues in 57 source files |
| Lockfile | `uv lock --check` | Consistent with `pyproject.toml` (133 packages resolved) |
| Offline tests | `uv run pytest -m "not network"` | 180 passed, 1 network test deselected; line coverage 97% (2,919 statements) |
| Dependency vulnerabilities | `pip-audit 2.9.0` on the locked runtime dependencies (all extras, no dev group) | No known vulnerabilities |
| Secrets | `detect-secrets 1.5.0` on every file git would track, hex-entropy detector off (SHA-256 provenance hashes) | No findings, after one false positive (a Windows registry path in `benchmarks/run.py`) was marked with an allowlist pragma |
| Workflow syntax | `actionlint 1.7.7` on `.github/workflows/ci.yml` | No errors |
| Idempotency | `tests/test_ops.py::test_warehouse_is_idempotent` | Two builds give identical gold tables and counts |
| Failure recovery | `test_interrupted_warehouse_leaves_previous_output`, `test_atomic_dir_restores_previous_directory_when_swap_fails`, `test_every_reader_refuses_a_gold_table_that_breaks_its_contract` | Previous artifacts are kept after an injected crash, a failed rename, or a contract violation |
| Data contracts on real data | `contracts.violations` on `small`, `pilot`, `study` gold tables | All pass (after tolerating a 1e-13 s quantile rounding artifact) |
| End-to-end CLI | `test_cli_end_to_end_writes_versioned_artifacts_and_json_logs` | `warehouse` then `reliability` as subprocesses on synthetic data; JSON logs and run metadata present |
| Mutation probes | Each new safeguard was disabled by hand and the suite re-run | Every probe made its test fail: atomic writes, swap rollback, reader contract checks (serving, research), logging of 500 errors |
| Independent reproduction | Seasonal-naive MAE on the 2025 test recomputed from the gold panel without the feature code | 18.187 vs 18.173 in the pipeline; the difference is the documented missing-lag fallback |
| Report traceability | 30+ numbers in docs/research_report.md re-derived from generated CSVs | All match after two corrections (docs/audit_report.md, M1) |
| Benchmarks | `uv run python benchmarks/run.py` | All 20 cases succeeded, twice: `20261207T012806Z` (before the first commit) and `20261207T041117Z` (commit `6b955ff`, clean tree) |
| Dashboard | Streamlit on the `study` artifacts; five pages opened in a browser and screenshotted, and one scenario run (`docs/images/`) | Pages render; the scenario ran in 4.4 s |

### Failed, or fixed during verification

- **Fixed: unhandled API errors.** They produced no access-log line. They are now logged as 500
  at ERROR level (tested).
- **Fixed: failed serving swap.** If the second rename failed, it deleted the previous serving
  folder on the next run. It now restores it (tested).
- **Fixed: duplicated contract error.** Two `ContractError` classes existed; now there is one,
  in `metropulse.contracts`.
- **Fixed: unsupported numbers in prose.** The research report's fit times, a memo figure
  (-0.66 → -0.64), the app's timing hint, and "laptop" in the README.
- **Fixed: multiple-comparison correction.** Intervals were not corrected. Comparison tables now
  carry Bonferroni simultaneous intervals for the headline family; one conclusion changed
  (docs/audit_report.md, H2).
- **Fixed: benchmark ingest row count.** It included the 265 zone-lookup rows. Script fixed and
  re-run.
- **Fixed: no git commits.** Commits:
  - `d203623`: initial.
  - `8b97948`: run metadata taken at step start, so committed reports no longer mark runs dirty.
  - `69bc3d8`: per-stage run records in the study's `run.json`.
  - The comparison, persistence and report stages are stamped `f87cced`; the benchmarks
    `6b955ff`.

  Older research, reliability and fleet run records still carry `commit: null`.

  **History rewrite (2026-12-07).** The six commits above were rewritten to remove a
  `Co-Authored-By` line from their messages. File contents, authors and dates are unchanged.
  The generated run records were not edited, so they name the pre-rewrite hashes:

  | In run records | Current commit |
  |---|---|
  | `d2f4252c69825f4fc0a28abf9bf68e23ca12253a` | `d203623` |
  | `ad00a834e9dffb1b21fb86fd305657deb19ff8e3` | `8b97948` |
  | `951ec91c2cef6ce5393aac470b7c8eb2b8dab214` | `6b955ff` |
  | `cadc8b1b5c9181ec6677a51df37e0c8e59fd2dab` | `69bc3d8` |
  | `9a09aa2285e7d66d91e770410eb9b1972ed83686` | `f87cced` |

  Each pair has the same file tree (`git rev-parse <commit>^{tree}`), so the code that produced
  a record is still exactly identifiable.

### Untested

- **Docker:** the image and `docker compose` (base and dev override) were never built or run;
  Docker is not installed on the development machine. The CI `image` job will be the first build.
- **GitHub Actions:** the workflow has never executed; only its syntax was checked (actionlint).
- **Network test:** `pytest -m network` (upstream TLC URLs) was not run in this pass.
- **MLflow for reliability and fleet runs:** `--track` is covered by a unit test writing a real
  MLflow SQLite store, but was not used on the `pilot` or `study` runs. MLflow holds research
  runs only.
- **Type checking of benchmarks:** `benchmarks/run.py` is linted and formatted, but outside the
  mypy file list.
- **Cold-cache performance:** ingest and warehouse were measured with files in the OS file cache.
- **Other machines, clusters, cloud:** nothing was tested beyond this desktop; docs/benchmarks.md
  keeps projections separate.
- **Linux and macOS:** the peak-memory code has a POSIX branch that never ran (CI runs tests,
  not the benchmarks).
- **Re-running the full study:** the tune, cv, ablation and final stages were not re-run in this
  pass (~1.8 h). Their outputs are from the earlier run. Only the comparison tables, the
  persistence check and the report were regenerated from cached predictions.

### Known limitations

See README, "Limitations", and docs/data_limitations.md. The most important:

- Completed trips only; no supply data.
- The forecasts assume operator-level real-time data.
- A single test year.
- The simulated fleet economics rest on an assumed fleet size and the 4-week-median forecast.
- One machine, no deployment.

### Recommended future work

1. Done: commits, regenerated comparison tables and benchmarks (see above). The next full
   study, reliability or fleet re-run will stamp the rest.
2. Let CI run once, and fix whatever the first Docker build and workflow run reveal.
3. Done after this report: `/forecasts` sped up ~3.5× by a file layout (docs/benchmarks.md,
   performance ledger). A remaining ~50 ms floor is Parquet decoding.
4. Add a public-data-feasible forecaster (lags ≥ the publication delay) to quantify the
   operator-view assumption.
5. Use the LightGBM forecasts and band in the optimizer instead of the 4-week median.
6. Add `benchmarks/` to the mypy file list.
