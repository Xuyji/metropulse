"""Phase 2 ablation protocol (ADR-0014): decision branches, source checks, and the stage end to end."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from metropulse import external, phase1, phase2
from metropulse.config import Settings
from test_experiments import _geojson
from test_external import _tables
from test_phase1 import phase1_settings  # noqa: F401  (fixture)
from test_research import study_settings  # noqa: F401  (fixture)

GROUPS = ["g1", "g2", "g3"]


def _inputs(ci: dict[str, tuple[float, float]], mae: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    comps, acc, cost = [], [], [{"candidate": "base", "fit_seconds": 10.0}]
    for g in GROUPS:
        lo, hi = ci.get(g, (0.98, 1.02))
        for sl in phase2.SLICES:
            comps.append({"slice": sl, "candidate": g, "ratio": 1.0, "fw_ci_low": lo if sl == "all zones" else 0.9,
                          "fw_ci_high": hi if sl == "all zones" else 1.1})  # fmt: skip
        acc.append({"slice": "all zones", "candidate": g, "mae": mae.get(g, 12.0)})
        cost.append({"candidate": g, "fit_seconds": 10.0})
    return pd.DataFrame(comps), pd.DataFrame(acc), pd.DataFrame(cost)


def _refit(hi: float, calls: list[list[str]]) -> phase2.Refit:
    def refit(retained: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        calls.append(retained)
        comps = pd.DataFrame([{"slice": sl, "candidate": "retained", "ratio": 0.97,
                               "fw_ci_low": 0.9, "fw_ci_high": hi if sl == "all zones" else 1.1}
                              for sl in phase2.SLICES])  # fmt: skip
        acc = pd.DataFrame([{"slice": "all zones", "candidate": "retained", "mae": 11.0}])
        cost = pd.DataFrame(
            [
                {"candidate": "base", "fit_seconds": 10.0},
                {"candidate": "retained", "fit_seconds": 12.0},
            ]
        )
        return comps, acc, cost

    return refit


@pytest.mark.parametrize(
    ("ci", "mae", "refit_hi", "adopted", "refits"),
    [
        ({}, {}, 0.99, [], 0),  # none passes: no external data, no combined fit
        ({"g2": (0.95, 0.99)}, {}, 0.99, ["g2"], 0),  # one passes: adopted alone
        (
            {"g1": (0.95, 0.99), "g3": (0.94, 0.985)},
            {"g1": 11.8, "g3": 11.6},
            0.99,
            ["g3", "g1"],
            1,
        ),
        (
            {"g1": (0.95, 0.99), "g3": (0.94, 0.985)},
            {"g1": 11.8, "g3": 11.6},
            1.01,
            ["g3"],
            1,
        ),  # set fails
    ],
)
def test_decide_groups_branches(ci: dict[str, tuple[float, float]], mae: dict[str, float], refit_hi: float,
                                adopted: list[str], refits: int) -> None:  # fmt: skip
    calls: list[list[str]] = []
    comps, acc, cost = _inputs(ci, mae)
    _, got, combined, comps2, _, cost2 = phase2.decide_groups(
        comps, acc, cost, GROUPS, _refit(refit_hi, calls)
    )
    assert got == adopted and len(calls) == refits
    if refits:
        assert calls[0] == ["g3", "g1"] and combined is not None  # retained set ordered by MAE
        assert "retained" in set(comps2["candidate"]) and "retained" in set(cost2["candidate"])


def test_failed_or_missing_source_blocks_the_ablation() -> None:
    tables = {g: pd.DataFrame() for g in external.GROUPS if g != "calendar_ext"}
    phase2.check_sources({"tables": {}}, tables)  # complete: fine
    with pytest.raises(RuntimeError, match="transit"):
        phase2.check_sources({"tables": {"transit": {"error": "HTTPError 503"}}}, tables)
    with pytest.raises(RuntimeError, match="airport"):
        phase2.check_sources({"tables": {}}, {g: t for g, t in tables.items() if g != "airport"})


def _write_external(s: Settings) -> None:
    d = external.ext_dir(s)
    hours = pd.date_range("2022-12-01", "2023-07-31 23:00", freq="h")
    for name, t in _tables(np.random.default_rng(3), hours).items():
        t.to_parquet(d / f"{name}.parquet")
    (d / "_manifest.json").write_text(json.dumps({"tables": {g: {"rows": 1, "first": "", "last": "", "bytes": 0}
                                                             for g in external.GROUPS if g != "calendar_ext"}}))  # fmt: skip


def test_ablation_end_to_end_and_cache_follows_the_data(phase1_settings: Settings) -> None:  # noqa: F811
    s = phase1_settings
    geo: dict[str, Any] = _geojson()
    _write_external(s)
    summary = phase2.run_ablation(s, geo)
    assert summary["groups_tested"] == list(external.GROUPS) and summary["family_size"] == len(
        external.GROUPS
    )
    assert set(summary["adopted"]) <= set(external.GROUPS) and summary["test_period_used"] is False
    comps = pd.read_csv(phase2.out_dir(s) / "ablation_comparisons.csv")
    assert {*external.GROUPS, "all_groups", "weather_oracle"} <= set(comps["candidate"])
    assert np.allclose(comps["family_alpha"].dropna(), 0.05 / len(external.GROUPS))
    cov = pd.read_csv(phase2.out_dir(s) / "coverage.csv")
    assert (cov.loc[cov["group"] == "weather_fcst", "missing_share"] < 0.01).all()
    report = phase2.write_report(s).read_text("utf-8")
    assert "## Ablation" in report and "weather_oracle" in report and "ceiling only" in report

    meta = next(phase2.work_dir(s).glob("ablate_*.json"))
    first_key = json.loads(meta.read_text("utf-8"))["key"]
    t = pd.read_parquet(external.ext_dir(s) / "weather_obs.parquet")
    t["precip"] *= (
        2  # the data changes (as with the rain fix): cached predictions must not be reused
    )
    t.to_parquet(external.ext_dir(s) / "weather_obs.parquet")
    phase2.run_ablation(s, geo)
    assert json.loads(meta.read_text("utf-8"))["key"]["data"] != first_key["data"]


def test_holdout_preflight_failure_spends_nothing(
    phase1_settings: Settings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = phase1_settings
    geo: dict[str, Any] = _geojson()
    df = phase1.dev_frame(s, geo)
    for family in ("lightgbm", "xgboost", "catboost"):
        phase1.run_hpo(s, df, family, n_trials=1)
    winner = phase1.run_select(s, df, geo)["winner"]
    phase1.run_drift(s, df, winner)
    phase2.out_dir(s).joinpath("phase2_summary.json").write_text(
        json.dumps({"adopted": []}), encoding="utf-8"
    )
    from metropulse import phase4

    (phase4.out_dir(s) / "phase4_summary.json").write_text(
        json.dumps({"winner": "nb_conformal"}), encoding="utf-8"
    )

    from metropulse import phase9
    from test_phase1 import freeze_ready

    freeze_ready(s, monkeypatch)
    phase9.freeze(s, geo)

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("model failed to fit")

    monkeypatch.setattr(phase1, "fit_recipe", boom)
    with pytest.raises(RuntimeError, match="failed to fit"):
        phase1.run_holdout(s, geo)
    assert not (phase1.out_dir(s) / "holdout_started.json").exists()
