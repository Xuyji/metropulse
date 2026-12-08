# ADR-0012: 2025 becomes a historical benchmark; new work is selected on 2024

- Status: Accepted
- Date: 2026-12-07

## Context
The forecasting study (ADR-0008) scored 2025 once, after every modeling choice was fixed. Any
further modeling that looks at 2025 results and then changes the model would turn the test set
into a tuning set while still calling it "untouched". Follow-up questions remain open:
- Can the high relative error in low-volume zones be reduced?
- Do holiday-aware or regime-aware intervals calibrate better?
- Do the simulated fleet results hold beyond one October fortnight?

## Decision
- **2025 is a historical benchmark from now on.** The original 2025 results stay where they are,
  unchanged. They are reported as "scored once in the original study" and are not called
  untouched again.
- **New modeling questions are answered on development data only.** `metropulse experiments`
  cuts the panel at `research.dev_end` (2024-12-31) before building features, so 2025 values
  cannot enter. Adoption rules are written in code (`experiments.ADOPT_RULE`) before the runs:
  - Point forecasts: a variant is adopted only if its Bonferroni simultaneous interval for the
    low-volume MAE ratio lies entirely below 1, and it is not significantly worse over all zones.
  - Intervals: a method is adopted only if it lowers the interval score, brings holiday coverage
    closer to 80%, and does not move overall coverage further from 80%.
- **If something is adopted,** it is scored on 2025 once, labelled "historical benchmark, second
  look", next to (not replacing) the original numbers. If nothing is adopted, 2025 is not touched.
- **Failed experiments are reported** with the same prominence as successful ones.
- **Reproducibility:**
  - Run metadata records the commit, the dirty flag, config hash, seed, key package versions,
    the `uv.lock` hash and the bronze-manifest hash.
  - `metropulse reproduce` re-runs tune, cv and final from a clean commit in a scratch directory
    and compares every table cell by cell with the stored results. Re-running `final` with an
    unchanged recipe checks reproducibility; it does not select anything.
- **Public dashboard:** a static page (`site/index.html`), generated from committed results and
  published by GitHub Pages. No server, no data download, a provenance label on every section.

## Consequences
- The headline 2025 numbers keep their meaning: one look, decided in advance.
- The 2024 experiments have less test data than 2025 (three 28-day folds for point forecasts,
  eleven evaluated months for intervals), so they can miss small effects. The reports say so.
- The interval experiment's monthly 2024 folds include the tuning folds' test months
  (Feb-Jun 2024), whose data helped choose the LightGBM hyperparameters. Absolute accuracy in
  those months is slightly optimistic. The calibration methods are compared on the same
  residuals, so their ranking is unaffected.
- The multi-window fleet study sizes the fleet for each window's own calibration period. Unmet
  demand is therefore comparable between policies within a window, not between windows.
- The fleet study's 2025 windows use 2025 demand as simulation input. That involves no model
  selection on 2025: the policies are fixed. It is still labelled simulated.
