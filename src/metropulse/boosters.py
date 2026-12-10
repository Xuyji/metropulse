"""One interface over LightGBM, XGBoost and CatBoost for the Phase 1 comparison (ADR-0013).

Same features, same early stopping (on the fold's validation window, MAE, 50 rounds of patience),
same categorical treatment of zone and borough, predictions clipped at 0. Optuna search spaces
for each library live here too, so the search and the refits share one code path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from metropulse.features import CATEGORICAL
from metropulse.ops import active_seconds

FAMILIES = ("lightgbm", "xgboost", "catboost")
PATIENCE = 50


@dataclass
class Fitted:
    family: str
    model: Any
    rounds: int
    fit_seconds: float
    features: list[str]
    params: dict[str, Any]


def _cats(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Zone and borough as pandas categories with a fixed universe, identical in every frame."""
    X = df[features].copy()
    for c in CATEGORICAL:
        if c in X:
            X[c] = pd.Categorical(X[c].astype("int64"), categories=list(range(0, 300)))
    return X


def fit_model(family: str, params: dict[str, Any], fit: pd.DataFrame, valid: pd.DataFrame,
              features: list[str], max_rounds: int, seed: int, threads: int = 0) -> Fitted:  # fmt: skip
    t0 = active_seconds()
    cats = [c for c in CATEGORICAL if c in features]
    model: Any
    if family == "lightgbm":
        import lightgbm as lgb

        # quantile objectives stop on their own loss; every other objective on absolute error
        metric = "quantile" if params.get("objective") == "quantile" else "l1"
        full = {**params, "metric": metric, "verbosity": -1, "seed": seed, "deterministic": True,
                "force_row_wise": True, **({"num_threads": threads} if threads else {})}  # fmt: skip
        tr = lgb.Dataset(fit[features], fit["target"], categorical_feature=cats)
        va = lgb.Dataset(valid[features], valid["target"], reference=tr)
        model = lgb.train(full, tr, num_boost_round=max_rounds, valid_sets=[va],
                          callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])  # fmt: skip
        rounds = int(model.best_iteration or max_rounds)
    elif family == "xgboost":
        import xgboost as xgb

        full = {**params, "eval_metric": "mae", "tree_method": "hist", "seed": seed, "verbosity": 0,
                **({"nthread": threads} if threads else {})}  # fmt: skip
        dtr = xgb.QuantileDMatrix(_cats(fit, features), fit["target"], enable_categorical=True)
        dva = xgb.QuantileDMatrix(
            _cats(valid, features), valid["target"], ref=dtr, enable_categorical=True
        )
        model = xgb.train(full, dtr, num_boost_round=max_rounds, evals=[(dva, "valid")],
                          early_stopping_rounds=PATIENCE, verbose_eval=False)  # fmt: skip
        rounds = int(model.best_iteration) + 1
    elif family == "catboost":
        from catboost import CatBoostRegressor, Pool

        # CatBoost evaluates MAE on the raw (log) scale for Tweedie/Poisson losses, which makes it
        # useless for early stopping; those losses stop on their own deviance instead.
        loss = str(params.get("loss_function", "RMSE"))
        stop_metric = loss if loss.startswith(("Tweedie", "Poisson")) else "MAE"
        model = CatBoostRegressor(**params, iterations=max_rounds, eval_metric=stop_metric, random_seed=seed,
                                  od_type="Iter", od_wait=PATIENCE, use_best_model=True, verbose=False,
                                  allow_writing_files=False, **({"thread_count": threads} if threads else {}))  # fmt: skip
        tr = Pool(fit[features], fit["target"], cat_features=cats)
        va = Pool(valid[features], valid["target"], cat_features=cats)
        model.fit(tr, eval_set=va)
        rounds = int(model.get_best_iteration()) + 1
    else:
        raise ValueError(f"unknown family {family!r}")
    return Fitted(family, model, rounds, active_seconds() - t0, list(features), dict(params))


def predict(m: Fitted, df: pd.DataFrame) -> np.ndarray:
    if m.family == "lightgbm":
        raw = m.model.predict(df[m.features], num_iteration=m.rounds)
    elif m.family == "xgboost":
        import xgboost as xgb

        raw = m.model.predict(xgb.DMatrix(_cats(df, m.features), enable_categorical=True),
                              iteration_range=(0, m.rounds))  # fmt: skip
    else:
        from catboost import Pool

        cats = [c for c in CATEGORICAL if c in m.features]
        loss = str(m.params.get("loss_function", "RMSE"))
        kind = "Exponent" if loss.startswith(("Tweedie", "Poisson")) else "RawFormulaVal"
        raw = m.model.predict(Pool(df[m.features], cat_features=cats), prediction_type=kind)
    return np.maximum(np.asarray(raw, dtype=float), 0.0)


def suggest(family: str, trial: Any) -> dict[str, Any]:
    """Optuna search space per library (ADR-0013)."""
    if family == "lightgbm":
        obj = trial.suggest_categorical("objective", ["tweedie", "poisson", "regression"])
        p = {"objective": obj,
             "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
             "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
             "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 5000, log=True),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
             "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True)}  # fmt: skip
        if obj == "tweedie":
            p["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
        return p
    if family == "xgboost":
        obj = trial.suggest_categorical(
            "objective", ["reg:tweedie", "count:poisson", "reg:squarederror"]
        )
        p = {"objective": obj,
             "eta": trial.suggest_float("eta", 0.03, 0.2, log=True),
             "max_depth": trial.suggest_int("max_depth", 4, 12),
             "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 1000.0, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
             "lambda": trial.suggest_float("lambda", 1e-3, 10.0, log=True), "max_bin": 256}  # fmt: skip
        if obj == "reg:tweedie":
            p["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
        return p
    if family == "catboost":
        loss = trial.suggest_categorical("loss", ["Tweedie", "Poisson", "RMSE"])
        p = {"learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
             "depth": trial.suggest_int("depth", 4, 10),
             "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
             "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
             "border_count": 128}  # fmt: skip
        if loss == "Tweedie":
            vp = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
            p["loss_function"] = f"Tweedie:variance_power={vp:.4f}"
        else:
            p["loss_function"] = loss
        return p
    raise ValueError(f"unknown family {family!r}")


def model_bytes(m: Fitted) -> int:
    """Serialized size of the fitted model (a proxy for deployment footprint)."""
    import pickle

    return len(pickle.dumps(m.model))


def latency_ms(m: Fitted, batch: pd.DataFrame, reps: int = 100) -> float:
    """p50 latency of one prediction call on `batch` (e.g. one hour of every zone)."""
    predict(m, batch)  # warm-up
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        predict(m, batch)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))
