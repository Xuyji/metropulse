# Phase 10 audit: the whole repository (2026-12-12)

A skeptical review of the code, the generated results and the documentation after Phases 1–9.
It builds on the original study's audit (docs/audit_report.md, 2026-12-07), which reproduced the
headline result independently and traced 30+ report numbers; those checks are not repeated. Each
finding is ranked and says whether it was **fixed** in this pass (with the commit) or is
**open**. The 2026 holdout has still not been scored; nothing here looked at 2026.

## How it was checked

- **What CI runs, run locally on the unpushed commits:** `uv lock --check`, `ruff check`,
  `ruff format --check`, `mypy` (strict, over `src`, `tests` and `app`) and
  `pytest -m "not network"`. Results are under *Verification* below.
- **Code read for each audit question:** feature lags and fold masks, the warehouse joins, the
  Phase 3 aggregation, every adoption rule (Phases 1, 2, 4, 5), the API table route, the caches
  that let long runs resume, run provenance, the Docker files and the workflows.
- **Probes on real data:** thread-count dependence of DuckDB aggregates (2025-03 trips); zones
  excluded by the Phase 3 volume filter; the dirty flags of every committed extended result.
- **Docs against results:** the README's WAPE table, headline ratio, record counts and
  reproduction claim were compared with the files they cite, and are now checked by a test.
- **Workflows:** run history read from the public GitHub API (last pushed commit `3e7ad11`).
- **Mutation checks:** each new test was shown to fail when the defect it guards is put back.

## Findings

### Critical

None found. No temporal or target leakage was found: every feature lag ends at or before the
forecast origin (`features.build_features`; the target is the only forward shift), fold masks
select on target dates, the holdout is cut out of every development frame, and Phase 7's
point-in-time check compares truncated and full panels mechanically.

### High

1. **CI would have failed on the next push** — *fixed* (`0e3f38b`). `mypy` over `tests/`
   reported 219 errors (pandas-stubs strictness) in tests written since the last push; I had
   been type-checking only `src/`. Fixed with typed scalar access; no test logic changed (the
   drift test's random draws are identical).
2. **Phase 5 adopted a winner chosen after looking, at an unadjusted level** — *fixed*
   (`0e3f38b`, ADR-0017 amendment 4). The rule took the cheapest of K policies and adopted it
   if its 95% interval excluded zero. Under no true difference, the best of K passes far more
   often than 5%. It now also needs a sign-flip p ≤ 0.05/K. Decided before any extended-profile
   Phase 5 simulation exists. Phases 1, 2 and 4 already selected under Bonferroni-simultaneous
   intervals.
3. **Phase 3 secondary outcomes were not reproducible across machines** — *fixed* (`d417fab`,
   ADR-0015 amendment 9). DuckDB's `approx_quantile` depends on the thread count: on 2025-03,
   1 versus 12 threads changed 36% of zone-day median waits (by up to 0.7%). Now exact
   (`quantile_cont`), with a test that runs the SQL at 1 and 8 threads and fails with
   `approx_quantile`. The monthly aggregate cache had no key and would have kept the old
   values; it is now keyed on the SQL and the source file. **Phase 3 must be rerun** for the
   committed results to reflect this.
4. **Run provenance could not show whether code was uncommitted** — *fixed for new runs*
   (`3f08d10`). Every committed extended result records `dirty=True`, mostly because untracked
   result folders count as changes. Run metadata now adds `code_dirty` (src, app, configs,
   pyproject, lock only). The existing Phase 1–3 results keep the ambiguous flag; the Phase 9
   freeze checks the code tree hash before the holdout, and Phase 3 is rerun under the new
   metadata.
5. **Two workflows deployed GitHub Pages and raced** — *fixed* (`319acde`, `601197a`).
   `pages.yml` published only `site/` at the root and failed on its last run; the Jekyll
   workflow publishes the repository, which the live URLs use. `pages.yml` was removed and the
   README points to the Jekyll workflow.

6. **Phase 4's anomaly stage crashed for the adopted interval method** — *fixed* (`624b00c`).
   Found when the real run adopted `regime`: the stage added the `regime` column to the scored
   month but not to the calibration history, so it failed with a `KeyError`. The synthetic tests
   had never adopted `regime`. Every month is now prepared as in the evaluate stage, and the
   end-to-end test runs the anomaly stage for every residual method the rule can adopt; it
   fails without the fix. Phase 4's tradeoff summary also lacked run metadata (`5de39d6`).

7. **The training–serving skew check compared the wrong zones** — *fixed* (`0dab73a`). Found
   when Phase 6 first ran on real data and crashed. The wait matrix dropped zones that had trips
   but never a recorded wait, while it was indexed with the trip matrix's column positions, so
   every later zone was compared against its neighbour's wait. Both matrices now cover every
   zone; a regression test reproduces the crash without the fix.

### Medium

8. **Hand-written README numbers had no check** — *fixed* (`df60725`). A test reads the WAPE
   table, the headline ratio and interval, the record counts and the reproduction claim from
   their source files; changing one digit in the README fails it. All current numbers matched.
9. **Resume caches without a key** — *partly fixed*: the development feature frame is now keyed on its code, inputs and config (tested); the rest are open. Phase 1's development feature frame
   (`dev_features.parquet`) and selection folds, and Phase 4's monthly predictions, are reused
   whenever the file exists. A code or config change would silently keep stale inputs. The
   results already produced came from single runs, and the Phase 9 freeze refuses a
   development frame that reaches past `dev_end`, but a keyed cache (as the warehouse, Phase 3,
   Phase 5 and Phase 9 now use) is the durable fix. Phase 4's cache was not changed while its
   prediction run was in progress.
10. **Phase 1 bootstrap intervals rest on few blocks** — *checked: the decision is robust*.
   Each 28-day selection fold offers four 7-day blocks (16 in total), and intervals from so few
   blocks can be too narrow. Recomputed with 14-day blocks and with whole folds resampled as
   clusters (`phase1 --stage sensitivity`, `phase1/select_block_sensitivity.csv`): `lgb_flow`'s
   simultaneous interval is 0.985–0.998, 0.988–0.997 and 0.988–0.996, and the same two
   candidates pass at every block length. Longer blocks also mean fewer independent units, so
   this shows the decision does not depend on the block length, not that the intervals are
   right. The single scoring of 2026 remains the real check.
11. **README and research report describe only the original study** — *open, planned*. The
   results of Phases 1–9 are in each phase's report and the dashboard, not yet in the README or
   research report; this was scheduled for after the holdout. The README still lists "repeat
   the evaluation on 2026" as future work. The app page count was corrected (`125191b`).

### Low

12. **Phase 3's trip filter differs slightly from the warehouse's** — *open*. Phase 3 does not
    reject pickups outside their file's month and keeps zones 264/265 in the descriptive flow
    table (they never enter the treated or control units). Across 2023–2025 the warehouse
    rejected 30,719 of 715,550,152 records on these rules, so the effect is below 0.005%.
13. **Phase 3's volume filter is not stated in its report** — *fixed*: stated in docs/policy_report.md and docs/dataset.md. Controls need 20 daily
    pre-period trips: this drops 4 of 191 control zones (2 Staten Island, 1 Queens, 1 Bronx;
    0.005% of control trips) and no treated zone. Negligible, but the report should say it.
14. **The Jekyll workflow's actions are not pinned to commit SHAs** — *fixed* (`11483c2`): pinned to the SHAs of the same tags; a test fails on any unpinned action. CI pins every
    action; the Pages workflow uses moving tags (`@v4`, `@v5`, `@v1`, `@v3`).
15. **Docker could not be built on this machine** — *open*. Docker is not installed here; the
    image is built and health-checked only by CI's `image` job, which last passed on `3e7ad11`.

### Checked and found sound

- **Joins:** the panel is a full zone × hour grid with left-joined counts; whole-city outages
  are marked missing rather than zero, and DST gap and repeat hours are flagged.
- **Baselines:** seasonal naive, 4-week median and count GLMs for forecasting; static,
  seasonal-naive and median policies plus a hindsight oracle for allocation.
- **Multiple testing:** Bonferroni or Holm in Phases 1, 2, 4, 6 and 9 (and now 5).
- **Causal language:** Phase 3 is labelled a difference-in-differences association everywhere
  it appears; no page or document calls it a causal effect.
- **Hardcoded results:** the app, API and site read every number from result files; none is a
  literal in code.
- **Security:** the API serves only whitelisted tables; no secrets in tracked files (CI's
  `detect-secrets` scan); Docker runs as a non-root user with data mounted read-only.
- **Uncertainty:** interval calibration uses only residuals observed before each month
  (tested); the reproduction of the original study matched all 33 tables with a maximum
  difference of 0.

## Verification

- **Lock, lint, format, types:** `uv lock --check`, `ruff check .`, `ruff format --check .` and
  `mypy` all pass (mypy: no issues in 110 source files, after finding 1).
- **Full suite** (`pytest -m "not network"`, as CI runs it, started at `19319a2`): **379 passed,
  1 deselected (the network test), 0 failed**; line coverage 90%. It ran for 9 h 39 min on a
  machine shared with the Phase 4 prediction run. The tests added afterwards were run on their
  own and pass: the Phase 5 decision rule, Phase 3 thread determinism, README consistency,
  provenance and the dashboard on committed results.
- **Least-covered modules:** `cli.py` 27% (thin dispatch), `ui/phases_view.py` 33% before the
  new dashboard test, `phase6.py` 53% and `lifecycle.py` 57% (the full monitoring and
  lifecycle runs are exercised in pieces, not end to end), `policy.py` 73%.
- **Mutation checks:** restoring `approx_quantile`, changing one README number, and letting
  frozen calibration see 2026 rows each make a test fail.
- **Docker:** not installed here; not built. CI's `image` job built and health-checked the image
  on the last pushed commit.
- **GitHub Actions:** on the last pushed commit (`3e7ad11`) `ci` and the Jekyll deployment
  passed and `pages` failed. The local commits since have not run on GitHub; they need a push.
- **Public demo:** https://xuyji.github.io/metropulse/site/index.html loads with 7 charts, a
  working zone selector and no console errors. It still shows the old build ("Completed trips,
  715,550,152"); the corrected page ("Accepted trips, 715,519,433") is committed locally and is
  published by the next push.
