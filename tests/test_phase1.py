"""Phase 1 protocol end to end on synthetic data (ADR-0013): every stage, in order."""

from __future__ import annotations

import itertools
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
    with pytest.raises(RuntimeError, match="Phase 2 decision"):
        phase1.run_holdout(s, geo)  # ADR-0013 amendment 4: not before Phase 2 is decided
    assert not (phase1.out_dir(s) / "holdout_started.json").exists()  # the refusal spent nothing
    from metropulse import phase2

    phase2.out_dir(s).joinpath("phase2_summary.json").write_text(
        json.dumps({"adopted": ["calendar_ext"]}), encoding="utf-8"
    )
    from metropulse import phase4

    p4 = phase4.out_dir(s) / "phase4_summary.json"
    for method, why in ((None, "Phase 4 decision"), ("qr", "needs quantile models")):
        if method:
            p4.write_text(json.dumps({"winner": method}), encoding="utf-8")
        with pytest.raises(RuntimeError, match=why):
            phase1.run_holdout(s, geo)
        assert not (phase1.out_dir(s) / "holdout_started.json").exists()  # nothing spent
    p4.write_text(json.dumps({"winner": "nb_conformal"}), encoding="utf-8")
    hold = phase1.run_holdout(s, geo)
    assert hold["scored_once"] and hold["rows"] > 0 and hold["external"] == ["calendar_ext"]
    assert 0 < hold["intervals"]["cov_80"] <= 1 and hold["intervals"]["wis"] > 0
    assert (
        json.loads((phase1.out_dir(s) / "holdout_intervals.json").read_text("utf-8"))["method"]
        == "nb_conformal"
    )
    acc = pd.read_csv(out / "holdout_accuracy.csv")
    assert {"lgb_incumbent", "seasonal_naive"} <= set(acc["model"])
    with pytest.raises(RuntimeError, match="already scored once"):
        phase1.run_holdout(s, geo)
    final = phase1.out_dir(s) / "holdout.json"
    final.rename(
        final.with_suffix(".bak")
    )  # even without the final marker, the start marker blocks
    with pytest.raises(RuntimeError, match="holdout_started"):
        phase1.run_holdout(s, geo)
    final.with_suffix(".bak").rename(final)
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


def _rule_inputs(rows: dict[str, dict[str, tuple[float, float]]], fit: dict[str, float],
                 mae: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """rows: candidate -> slice -> (fw_ci_low, fw_ci_high); other candidates get a neutral row."""
    comps, cost, acc = [], [{"candidate": "lgb_incumbent", "fit_seconds": 100.0}], []
    for cand in phase1.CANDIDATES:
        for sl in ("all zones", "low-volume zones", "near holiday"):
            lo, hi = rows.get(cand, {}).get(sl, (0.98, 1.02))
            comps.append(
                {
                    "slice": sl,
                    "candidate": cand,
                    "ratio": (lo + hi) / 2,
                    "fw_ci_low": lo,
                    "fw_ci_high": hi,
                }
            )
        cost.append({"candidate": cand, "fit_seconds": fit.get(cand, 100.0)})
        acc.append({"slice": "all zones", "candidate": cand, "mae": mae.get(cand, 12.0)})
    return pd.DataFrame(comps), pd.DataFrame(cost), pd.DataFrame(acc)


@pytest.mark.parametrize(
    ("rows", "fit", "mae", "winner"),
    [
        ({}, {}, {}, "lgb_incumbent"),  # nothing clearly better: the incumbent stays
        ({"lgb_optuna": {"all zones": (0.95, 0.99)}}, {}, {}, "lgb_optuna"),
        (
            {"lgb_optuna": {"all zones": (0.95, 0.99), "near holiday": (1.01, 1.10)}},
            {},
            {},
            "lgb_incumbent",
        ),
        (
            {"lgb_optuna": {"all zones": (0.95, 0.99), "low-volume zones": (1.01, 1.10)}},
            {},
            {},
            "lgb_incumbent",
        ),
        (
            {"cat_optuna": {"all zones": (0.97, 0.995)}},
            {"cat_optuna": 400.0},
            {},
            "lgb_incumbent",
        ),  # heavy: needs < 0.99
        ({"cat_optuna": {"all zones": (0.96, 0.985)}}, {"cat_optuna": 400.0}, {}, "cat_optuna"),
        (
            {"lgb_optuna": {"all zones": (0.95, 0.99)}, "xgb_optuna": {"all zones": (0.94, 0.98)}},
            {},
            {"lgb_optuna": 11.5, "xgb_optuna": 11.7},
            "lgb_optuna",
        ),  # several pass: lowest MAE wins
    ],
)
def test_adoption_rule_is_applied_mechanically(
    rows: dict[str, dict[str, tuple[float, float]]],
    fit: dict[str, float],
    mae: dict[str, float],
    winner: str,
) -> None:
    _, decided = phase1.decide_candidates(*_rule_inputs(rows, fit, mae))
    assert decided == winner


def test_adoption_rule_ignores_an_empty_slice() -> None:
    comps, cost, acc = _rule_inputs({"lgb_optuna": {"all zones": (0.95, 0.99)}}, {}, {})
    comps = comps[comps["slice"] != "near holiday"]  # no holiday rows at all
    assert phase1.decide_candidates(comps, cost, acc)[1] == "lgb_optuna"


def test_cadence_rule() -> None:
    def c(name: str, ratio: float, hi: float) -> dict[str, Any]:
        return {"cadence": name, "ratio": ratio, "fw_ci_high": hi}

    assert phase1.choose_cadence([c("quarterly", 0.99, 1.01), c("monthly", 0.98, 1.0)]) == "static"
    assert (
        phase1.choose_cadence([c("quarterly", 0.99, 0.995), c("monthly", 0.97, 0.99)]) == "monthly"
    )


def test_trigger_refits_only_after_real_degradation_and_cooldown() -> None:
    from datetime import date, timedelta

    start, end = date(2025, 1, 1), date(2025, 3, 31)
    bad_from = date(2025, 2, 10)
    seen: list[tuple[date, date]] = []

    def recent(origin: date, t: date) -> float:
        seen.append((origin, t))
        return 15.0 if t >= bad_from and origin < bad_from else 10.0

    origins = phase1.plan_trigger_origins(start, end, recent, lambda o: 10.0)
    assert origins[0] == start and origins[1] >= bad_from  # no refit before the error rose
    assert all((b - a).days >= phase1.TRIGGER_COOLDOWN_DAYS for a, b in itertools.pairwise(origins))
    assert all(
        t.weekday() == 0 and (t - o) >= timedelta(days=phase1.TRIGGER_COOLDOWN_DAYS)
        for o, t in seen
    )
    assert phase1.plan_trigger_origins(start, end, lambda o, t: 11.4, lambda o: 10.0) == [
        start
    ]  # below 1.15x


def test_cadence_predictions_fit_only_the_requested_cadence(phase1_settings: Settings) -> None:
    s = phase1_settings
    df = phase1.dev_frame(s, _geojson())
    cache: dict[Any, Any] = {}
    r = s.research
    assert r is not None
    res = phase1.cadence_predictions(
        s, df, "lgb_incumbent", r.selection_origins[0], r.dev_end, cache, cadences=("static",)
    )
    assert set(res) == {"static", "rows"} and len(cache) == 1  # one fit, not one per cadence origin
