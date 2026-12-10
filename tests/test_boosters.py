"""The three gradient-boosting libraries behind one interface (Phase 1, ADR-0013)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("catboost")
pytest.importorskip("optuna")

from metropulse.boosters import FAMILIES, fit_model, latency_ms, model_bytes, predict, suggest

FEATS = ["zone", "borough", "target_hour", "y_origin"]


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    zone = rng.integers(1, 21, n)
    hour = rng.integers(0, 24, n)
    lam = (zone / 4.0) * (1 + np.sin(2 * np.pi * hour / 24)) + 0.2
    return pd.DataFrame({"zone": zone, "borough": (zone % 3).astype("int16"), "target_hour": hour,
                         "y_origin": rng.poisson(lam).astype("float32"), "target": rng.poisson(lam).astype(float),
                         "lam": lam})  # fmt: skip


@pytest.mark.parametrize(
    ("family", "params"),
    [
        (
            "lightgbm",
            {
                "objective": "tweedie",
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_data_in_leaf": 20,
            },
        ),
        ("xgboost", {"objective": "reg:tweedie", "eta": 0.1, "max_depth": 6}),
        (
            "catboost",
            {"loss_function": "Tweedie:variance_power=1.5", "learning_rate": 0.1, "depth": 6},
        ),
        ("catboost", {"loss_function": "Poisson", "learning_rate": 0.1, "depth": 6}),
        ("catboost", {"loss_function": "RMSE", "learning_rate": 0.1, "depth": 6}),
    ],
)
def test_each_family_fits_on_the_count_scale(family: str, params: dict[str, object]) -> None:
    fit, valid, test = _frame(6000, 0), _frame(1500, 1), _frame(3000, 2)
    m = fit_model(family, params, fit, valid, FEATS, max_rounds=300, seed=0, threads=2)
    pred = predict(m, test)
    assert pred.min() >= 0 and 1 <= m.rounds <= 300
    # On the count scale: mean close to the true mean, and clearly better than a constant.
    assert abs(pred.mean() - test["lam"].mean()) < 0.15 * test["lam"].mean()
    mae = np.abs(pred - test["target"]).mean()
    assert mae < np.abs(test["target"].mean() - test["target"]).mean()
    assert model_bytes(m) > 0 and latency_ms(m, test.head(263), reps=3) > 0


def test_search_spaces_produce_valid_parameters() -> None:
    import optuna

    for family in FAMILIES:
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        for _ in range(5):
            trial = study.ask()
            p = suggest(family, trial)
            study.tell(trial, 1.0)
            assert p  # every sampled configuration is complete
            if family == "catboost":
                assert str(p["loss_function"]).split(":")[0] in {"Tweedie", "Poisson", "RMSE"}


def test_lightgbm_quantile_models_stop_on_quantile_loss() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    d = pd.DataFrame({"x": rng.uniform(0, 10, n)})
    d["target"] = d["x"] + rng.exponential(2, n)
    fit, valid = d.iloc[:3000], d.iloc[3000:]
    m = fit_model("lightgbm", {"objective": "quantile", "alpha": 0.9, "learning_rate": 0.05,
                                         "num_leaves": 7, "min_data_in_leaf": 20}, fit, valid, ["x"], 300, 0)  # fmt: skip
    assert set(m.model.best_score["valid_0"]) == {
        "quantile"
    }  # early stopping watched the quantile loss
    below = valid["target"].to_numpy() <= predict(m, valid)
    assert abs(float(np.mean(below)) - 0.9) < 0.04
