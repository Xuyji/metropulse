"""Re-run the forecasting study from a committed tree and compare it with the stored results.

`metropulse --profile study reproduce` re-runs tune, cv and final in a scratch location, so the
original artifacts (reports/generated/actual/<profile>/research) are never touched. The gold
panel and zones are hardlinked, not copied. Every CSV both runs produced is compared cell by
cell, and the outcome is written to reports/generated/reproduction/<commit>/reproduction.json + .md.

Re-running `final` scores the 2025 targets again with an *unchanged* model recipe: it checks
that the stored numbers are reproducible; it is not a new model selection.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.config import Settings
from metropulse.ops import git_commit, log, write_json

STAGES = ("tune", "cv", "final")
WALL_CLOCK = {"fit_seconds", "predict_seconds", "total_seconds", "wall_seconds"}


def _scratch(settings: Settings, root: Path) -> Settings:
    gold, new_gold = (
        settings.paths.data_dir / "gold" / settings.profile,
        root / "data" / "gold" / settings.profile,
    )
    new_gold.mkdir(parents=True, exist_ok=True)
    for name in ("panel.parquet", "zones.parquet"):
        (new_gold / name).unlink(missing_ok=True)
        os.link(gold / name, new_gold / name)
    bronze = root / "data" / "bronze"
    bronze.mkdir(parents=True, exist_ok=True)
    manifest = settings.paths.data_dir / "bronze" / "_manifest.json"
    if manifest.exists():  # recorded in the run metadata as the dataset fingerprint
        shutil.copy(manifest, bronze / "_manifest.json")
    paths = settings.paths.model_copy(
        update={"data_dir": root / "data", "reports_dir": root / "reports"}
    )
    return settings.model_copy(update={"paths": paths})


def compare_tables(original: Path, rerun: Path, rtol: float = 1e-9) -> pd.DataFrame:
    """One row per CSV present in both directories: shape match and the largest numeric
    relative difference (0 = identical). Wall-clock columns are left out of the comparison (they
    are never reproducible); every other column, including MAE and boosting rounds in the
    timing tables, must match."""
    rows = []
    for new in sorted(rerun.glob("*.csv")):
        old = original / new.name
        if not old.exists():
            continue
        a, b = pd.read_csv(old), pd.read_csv(new)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            rows.append(
                {"table": new.name, "same_shape": False, "max_rel_diff": np.nan, "identical": False}
            )
            continue
        clock = [c for c in a.columns if c in WALL_CLOCK]
        a, b = a.drop(columns=clock), b.drop(columns=clock)
        num = a.select_dtypes("number").columns
        x, y = a[num].to_numpy(float), b[num].to_numpy(float)
        same_nan = np.isnan(x) == np.isnan(y)
        diff = np.abs(x - y) / np.maximum(np.abs(x), 1e-12)
        worst = float(np.nanmax(diff)) if diff.size and not np.isnan(diff).all() else 0.0
        worst = worst if same_nan.all() else float("inf")  # a value appeared or vanished
        text_same = (
            a.drop(columns=num)
            .fillna("")
            .astype(str)
            .equals(b.drop(columns=num).fillna("").astype(str))
        )
        rows.append({"table": new.name, "same_shape": True, "max_rel_diff": worst,
                     "identical": bool(text_same and worst <= rtol),
                     "note": f"wall-clock columns not compared: {', '.join(clock)}" if clock else ""})  # fmt: skip
    return pd.DataFrame(rows)


def reproduce(
    settings: Settings, out_root: Path | None = None, compare_only: bool = False
) -> dict[str, Any]:
    """Re-run tune, cv and final from a committed tree (or, with compare_only, re-use the scratch
    outputs of an earlier run in out_root) and compare them with the stored results."""
    from metropulse.study import run_study

    code = git_commit()
    short = (code["commit"] or "uncommitted")[:7]
    root = out_root or settings.paths.data_dir / "reproduction" / short
    s = _scratch(settings, root) if not compare_only else settings.model_copy(update={"paths": settings.paths.model_copy(
        update={"data_dir": root / "data", "reports_dir": root / "reports"})})  # fmt: skip
    if not compare_only:
        log("reproduce.start", commit=code["commit"], dirty=code["dirty"], root=str(root))
        run_study(s, STAGES, track=False)
    original = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "research"
    rerun = s.paths.reports_dir / "generated" / "actual" / settings.profile / "research"
    table = compare_tables(original, rerun)
    best_same = json.loads((original / "best_params.json").read_text("utf-8")) == json.loads(
        (rerun / "best_params.json").read_text("utf-8")
    )
    stage_runs = json.loads((rerun / "run.json").read_text("utf-8"))["stage_runs"]
    run_commit = (stage_runs["final"]["commit"] or "uncommitted")[:7]
    report_dir = settings.paths.reports_dir / "generated" / "reproduction" / run_commit
    result = {
        "run_commit": stage_runs["final"]["commit"], "run_dirty": stage_runs["final"]["dirty"],
        "compared_at_commit": code["commit"], "compared_dirty": code["dirty"], "stages": list(STAGES),
        "best_params_identical": best_same,
        "tables_compared": len(table), "tables_identical": int(table["identical"].sum()),
        "tables": table.to_dict("records"), "run": stage_runs["final"],
    }  # fmt: skip
    write_json(report_dir / "reproduction.json", result)
    lines = [f"# Reproduction of the forecasting study at `{run_commit}`", "",
             f"- Stages re-run: {', '.join(STAGES)} (ablation and EDA not re-run), at commit `{run_commit}`, "
             f"tree dirty at start: {stage_runs['final']['dirty']}.",
             f"- Compared with the stored results by the code at commit `{short}` (dirty: {code['dirty']}).",
             f"- Tuned hyperparameters identical: {best_same}.",
             f"- Tables identical: {result['tables_identical']} of {result['tables_compared']}"
             " (wall-clock columns excluded; every other cell compared).", "",
             "| Table | Identical | Max relative difference | Note |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {r['table']} | {r['identical']} | {r['max_rel_diff']:.3g} | {r.get('note', '')} |"
              for r in result["tables"]]  # fmt: skip
    (report_dir / "reproduction.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("reproduce.done", identical=result["tables_identical"], compared=result["tables_compared"])
    return result
