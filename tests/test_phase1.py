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


def freeze_ready(s: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """What Phase 9's freeze needs besides the Phase 1, 2 and 4 decisions (ADR-0021): stub Phase 5
    and 6 decision files, a clean tree, and a reference month inside the synthetic data."""
    from datetime import date

    from metropulse import phase9

    files = phase9.decision_files(s)
    for key in ("phase5_decision", "phase6_thresholds"):
        files[key].parent.mkdir(parents=True, exist_ok=True)
        files[key].write_text(json.dumps({"stub": key}), encoding="utf-8")
    monkeypatch.setattr(phase9, "tree_is_clean", lambda: True)
    monkeypatch.setattr(
        phase9, "code_state", lambda: {"src_tree": "frozen-tree", "src_dirty": False}
    )
    # a year before the synthetic holdout has no data; the month before it stands in
    monkeypatch.setattr(
        phase9, "reference_period", lambda st: (date(2023, 5, 1), date(2023, 5, 31))
    )


def test_phase1_stages_run_in_order_and_holdout_runs_once(
    phase1_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    sens = phase1.run_block_sensitivity(s)  # longer bootstrap blocks; ratios do not change
    assert set(sens["block_days"]) == set(phase1.SENSITIVITY_BLOCKS)
    assert len(sens) == len(phase1.SENSITIVITY_BLOCKS) * len(phase1.CANDIDATES)
    base = comps[comps["slice"] == "all zones"].set_index("candidate")["ratio"]
    for _, row in sens.iterrows():
        assert row["ratio"] == pytest.approx(base[row["candidate"]])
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
    with pytest.raises(RuntimeError, match="no freeze record"):  # ADR-0021: freeze first
        phase1.run_holdout(s, geo)
    assert not (phase1.out_dir(s) / "holdout_started.json").exists()
    from metropulse import external, phase9

    freeze_ready(s, monkeypatch)
    frozen = phase9.freeze(s, geo)
    assert frozen["dev_data_only"] and len(frozen["decisions"]) == len(phase9.decision_files(s))
    ref = pd.read_parquet(phase9.work_dir(s) / "reference_2025.parquet")
    assert ref["target_date"].max() <= r.dev_end and {"winner_static", "seasonal_naive"} <= set(ref)
    p4.write_text(json.dumps({"winner": "nb_conformal", "edited": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since the freeze"):
        phase1.run_holdout(s, geo)
    assert not (phase1.out_dir(s) / "holdout_started.json").exists()  # nothing spent
    p4.write_text(json.dumps({"winner": "nb_conformal"}), encoding="utf-8")
    for code in (
        {"src_tree": "edited-tree", "src_dirty": False},
        {"src_tree": "frozen-tree", "src_dirty": True},
    ):
        monkeypatch.setattr(phase9, "code_state", lambda c=code: c)
        with pytest.raises(RuntimeError, match="code under src/ changed"):
            phase1.run_holdout(s, geo)
        assert not (phase1.out_dir(s) / "holdout_started.json").exists()
    monkeypatch.setattr(
        phase9, "code_state", lambda: {"src_tree": "frozen-tree", "src_dirty": False}
    )
    fits: list[Any] = []
    real_fit = phase1.fit_recipe

    def recording_fit(st: Settings, name: str, d: pd.DataFrame, origin: Any, *a: Any) -> Any:
        fits.append((name, origin, tuple(a[0]) if a else ()))
        return real_fit(st, name, d, origin, *a)

    monkeypatch.setattr(phase1, "fit_recipe", recording_fit)
    hold = phase1.run_holdout(s, geo)
    start = r.dev_end + pd.Timedelta(days=1)
    extra = tuple(c for g in frozen["external"] for c in external.GROUPS[g])
    assert extra and (frozen["recipe"], start, extra) not in fits  # the saved model, not a refit
    assert (frozen["recipe"], start, ()) in fits  # the incumbent comparator is refit as before
    started = json.loads((phase1.out_dir(s) / "holdout_started.json").read_text("utf-8"))
    assert started["frozen_model_sha256"] == frozen["model_sha256"]
    q = np.load(phase1.work_dir(s) / "holdout_quantiles.npz")
    # one holdout month: no 2026 residual is observed yet, so adaptive equals frozen calibration
    np.testing.assert_allclose(q["adaptive"], q["frozen"])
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
    _phase9_analysis(s)
    report = phase1.write_report(s).read_text("utf-8")
    for section in (
        "Optuna search",
        "Model selection",
        "Hierarchy",
        "Retraining cadence",
        "Unseen evaluation",
    ):
        assert section in report


def _phase9_analysis(s: Settings) -> None:
    """analyse and report on the synthetic holdout, with stub policy and monitor replays."""
    from metropulse import phase9

    out = phase9.out_dir(s)
    cbd = s.paths.data_dir / "bronze" / "external" / "raw" / "policy" / "cbd_taxi_zones.csv"
    cbd.parent.mkdir(parents=True, exist_ok=True)
    cbd.write_text("Taxi Zone\n1\n2\n", encoding="utf-8")
    q4 = {"diff": -1.5, "ci_low": -2.5, "ci_high": -0.4, "p": 0.01, "days": 70, "clusters": 10}
    (out / "policy_2026.json").write_text(json.dumps({"confirmatory": q4, "adopted_policy": "lgb_point", "q4_policy": "lgb_point",
                                                      "windows": [["w", "2023-06-05"]], "od_months": ["2023-04"]}))  # fmt: skip
    pd.DataFrame(
        [{"year": 2026, "policy": "lgb_point", "reference": "static_historical", **q4}]
    ).to_csv(out / "policy_pairs.csv", index=False)
    (out / "monitor_2026.json").write_text(json.dumps({"thresholds": {"identical": True}, "budget_per_family_week": 1 / 26,
                                                       "alert_rate_2026": {"coverage": 0.1}, "alert_rate_2025": {"coverage": 0.0}}))  # fmt: skip
    res = phase9.analyse(s)
    c = res["confirmatory"]
    assert set(res["holm_adjusted_p"]) == {k for k, v in c.items() if v is not None}
    assert all(res["holm_adjusted_p"][k] >= c[k]["p"] for k in res["holm_adjusted_p"])
    assert (
        c["q1_skill_vs_2025"]["ci_low"]
        <= c["q1_skill_vs_2025"]["ratio"]
        <= c["q1_skill_vs_2025"]["ci_high"]
    )
    assert 0 <= c["q3_coverage_80"]["coverage"] <= 1 and set(res["conclusions"]) >= {
        "q1",
        "q3",
        "q4",
    }
    acc = pd.read_csv(out / "accuracy_slices.csv")
    assert set(acc["year"]) == {2025, 2026} and {"congestion_zone", "borough_name", "hour"} <= set(
        acc["dim"]
    )
    assert set(pd.read_csv(out / "intervals_frozen_vs_adaptive.csv")["calibration"]) == {
        "adaptive",
        "frozen",
    }
    with pytest.raises(RuntimeError, match="already ran"):
        phase9.analyse(s)  # ADR-0021: no silent second look
    phase9.analyse(s, incident="test rerun")
    assert json.loads((out / "incidents.json").read_text("utf-8"))[0]["reason"] == "test rerun"
    report = phase9.write_report(s).read_text("utf-8")
    assert "Confirmatory questions" in report and "Incident in `analyse`: test rerun" in report
    assert "nan" not in report.split("## Temporal shift")[0].lower()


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


def test_dev_frame_cache_is_rebuilt_when_its_inputs_change(phase1_settings: Settings) -> None:
    import os

    s = phase1_settings
    geo: dict[str, Any] = _geojson()
    first = phase1.dev_frame(s, geo)
    cache = phase1.work_dir(s) / "dev_features.parquet"
    built = cache.stat().st_mtime_ns
    pd.testing.assert_frame_equal(phase1.dev_frame(s, geo), first)
    assert cache.stat().st_mtime_ns == built  # same inputs: reused
    panel = s.paths.data_dir / "gold" / s.profile / "panel.parquet"
    st = panel.stat()
    os.utime(panel, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    try:
        phase1.dev_frame(s, geo)
    finally:
        os.utime(panel, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert cache.stat().st_mtime_ns != built  # a changed panel file: rebuilt
