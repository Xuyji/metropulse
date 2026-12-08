"""Phase 1 protocol end to end on synthetic data (ADR-0013): every stage, in order."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("catboost")
pytest.importorskip("optuna")

from metropulse import phase1
from metropulse.config import Settings
from test_experiments import _geojson
from test_research import study_settings  # noqa: F401  (module-scoped fixture)


@pytest.fixture
def phase1_settings(
    study_settings: Settings,  # noqa: F811  (the imported fixture, requested by name)
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Settings:
    """The synthetic study, with its own report/work dirs and a stub flow graph (no bronze files)."""
    s = study_settings.model_copy(
        update={
            "paths": study_settings.paths.model_copy(update={"reports_dir": tmp_path / "reports"})
        }
    )
    inc = s.paths.reports_dir / "generated" / "actual" / "study" / "research"
    inc.mkdir(parents=True)
    (inc / "best_params.json").write_text(json.dumps({"best_params": {
        "objective": "tweedie", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 50}}), encoding="utf-8")  # fmt: skip
    w = np.zeros((263, 263))
    w[0, 1:6] = 0.2  # zone 1 is fed by zones 2..6
    monkeypatch.setattr(phase1, "flow_matrix", lambda bronze: w)
    (phase1.work_dir(s) / "dev_features.parquet").unlink(missing_ok=True)
    return s


def test_phase1_stages_run_in_order_and_holdout_runs_once(phase1_settings: Settings) -> None:
    s = phase1_settings
    geo: dict[str, Any] = _geojson()
    df = phase1.dev_frame(s, geo)
    r = s.research
    assert r is not None
    assert df["target_date"].max() <= r.dev_end  # development frame never reaches the unseen period
    assert {"knn_y_origin", "up_y_origin", "near_holiday"} <= set(df.columns)
    for family in ("lightgbm", "xgboost", "catboost"):
        res = phase1.run_hpo(s, df, family, n_trials=3)
        assert res["trials_finished"] == 3 and res["best_params"]
    summary = phase1.run_select(s, df, geo)
    out = phase1.out_dir(s)
    comps = pd.read_csv(out / "select_comparisons.csv")
    assert set(comps["candidate"]) == set(phase1.CANDIDATES)
    assert np.allclose(comps["family_alpha"].dropna(), 0.05 / (len(phase1.CANDIDATES) * 3))
    empty = comps[comps["family_alpha"].isna()]  # synthetic folds hold no federal holiday
    assert (empty["slice"] == "near holiday").all() and (empty["note"] == "no rows").all()
    hier = pd.read_csv(out / "hierarchy_levels.csv")
    assert {"bottom_up", "wls_structural", "mint_shrink"} <= set(hier["method"])
    assert summary["winner"] in {"lgb_incumbent", *phase1.CANDIDATES}
    assert summary["feature_stability"]["mean_top5_jaccard"] >= 0
    drift = phase1.run_drift(s, df, summary["winner"])
    assert drift["adopted_cadence"] in {"static", "quarterly", "monthly", "triggered"}
    hold = phase1.run_holdout(s, geo)
    assert hold["scored_once"] and hold["rows"] > 0
    acc = pd.read_csv(out / "holdout_accuracy.csv")
    assert {"lgb_incumbent", "seasonal_naive"} <= set(acc["model"])
    with pytest.raises(RuntimeError, match="already scored once"):
        phase1.run_holdout(s, geo)
    report = phase1.write_report(s).read_text("utf-8")
    for section in (
        "Optuna search",
        "Model selection",
        "Hierarchy",
        "Retraining cadence",
        "Unseen evaluation",
    ):
        assert section in report


def test_stack_weights_are_a_convex_combination() -> None:
    rng = np.random.default_rng(0)
    y = rng.poisson(10, 500).astype(float)
    p = pd.DataFrame({"lgb_optuna": y + rng.normal(0, 1, 500), "xgb_optuna": y + rng.normal(0, 3, 500),
                      "cat_optuna": rng.normal(10, 5, 500), "target": y})  # fmt: skip
    w = phase1._stack_weights([p])
    assert w is not None and np.isclose(w.sum(), 1) and (w >= 0).all() and w[0] > w[2]
    assert phase1._stack_weights([]) is None
