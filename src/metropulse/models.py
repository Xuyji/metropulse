"""LightGBM quantile regression: one booster per quantile, shared feature set."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from metropulse.intervals import Array

PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
}


def fit_quantiles(
    X: pd.DataFrame,
    y: pd.Series,
    quantiles: tuple[float, ...],
    categorical: list[str],
    rounds: int,
    seed: int,
) -> list[lgb.Booster]:
    data = lgb.Dataset(X, y, categorical_feature=categorical, free_raw_data=False)
    return [
        lgb.train({**PARAMS, "alpha": q, "seed": seed}, data, num_boost_round=rounds)
        for q in quantiles
    ]


def predict(boosters: list[lgb.Booster], X: pd.DataFrame) -> Array:
    """(n, k) matrix of raw quantile predictions, columns in the order of the boosters."""
    return np.column_stack([b.predict(X) for b in boosters]).astype(float)
