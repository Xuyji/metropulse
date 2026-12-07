"""Baselines and count regressions, all direct (one fit per horizon, no recursion).

- seasonal_naive: trips in the same wall-clock hour one week before the target.
- hist_median_4wk: median of the same hour in each of the 4 previous weeks (NaN-robust).
- poisson_glm / negbin_glm: log-link count regressions on log1p lags, holiday, and Fourier
  terms of hour-of-week. NB2 dispersion alpha is estimated by the Cameron-Trivedi auxiliary
  regression on the Poisson fit, then the NB GLM is fit with alpha fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from metropulse.evaluation import Array

LOG_LAGS = ["y_origin", "y_same_hour_last_week", "y_same_hour_4wk_mean", "y_roll24", "y_roll168",
            "city_origin"]  # fmt: skip
FOURIER_K = 4  # harmonics of the 168-hour week


def seasonal_naive(df: pd.DataFrame) -> Array:
    return df["y_same_hour_last_week"].to_numpy(float)


def hist_median_4wk(df: pd.DataFrame) -> Array:
    return df["y_same_hour_4wk_median"].to_numpy(float)


def with_fallback(pred: Array, df: pd.DataFrame) -> Array:
    """Baselines have no value after a missing/DST hour; fall back to the 7-day mean, then 0,
    so every model is scored on every row (the fallback share is reported)."""
    out = np.where(np.isnan(pred), df["y_roll168"].to_numpy(float), pred)
    return np.nan_to_num(out, nan=0.0)


def design(df: pd.DataFrame) -> Array:
    """Count-model design matrix. A missing lag (after a missing or DST hour) is replaced by the
    7-day rolling mean at the origin, then 0."""
    fallback = np.log1p(df["y_roll168"].to_numpy(float))
    cols = [np.ones(len(df))]
    for c in LOG_LAGS:
        v = np.log1p(df[c].to_numpy(float))
        v = np.where(np.isnan(v), fallback, v)
        cols.append(np.nan_to_num(v, nan=0.0))
    cols.append(df["target_holiday"].to_numpy(float))
    how = (df["target_dow"].to_numpy(float) * 24 + df["target_hour"].to_numpy(float)) / 168
    for k in range(1, FOURIER_K + 1):
        cols += [np.sin(2 * np.pi * k * how), np.cos(2 * np.pi * k * how)]
    return np.column_stack(cols)


@dataclass
class CountGLM:
    family: str  # "poisson" | "negbin"
    params: Array
    alpha: float = 0.0  # NB2 dispersion; 0 for Poisson

    def predict(self, df: pd.DataFrame) -> Array:
        return np.exp(np.clip(design(df) @ self.params, -30, 30))

    def log_score(self, y: Array, mu: Array) -> Array:
        """Negative log predictive likelihood per observation (lower is better)."""
        if self.family == "poisson":
            return -np.asarray(stats.poisson.logpmf(y, np.maximum(mu, 1e-9)), dtype=float)
        n = 1 / self.alpha
        return -np.asarray(stats.nbinom.logpmf(y, n, n / (n + np.maximum(mu, 1e-9))), dtype=float)


def nb2_alpha(y: Array, mu: Array) -> float:
    """Cameron & Trivedi (1990): regress ((y - mu)^2 - y) / mu on mu without intercept."""
    z = ((y - mu) ** 2 - y) / mu
    return float(max(np.sum(mu * z) / np.sum(mu**2), 1e-6))


def fit_count_glm(df: pd.DataFrame, family: str) -> CountGLM:
    X, y = design(df), df["target"].to_numpy(float)
    pois = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    if family == "poisson":
        return CountGLM("poisson", np.asarray(pois.params))
    alpha = nb2_alpha(y, np.asarray(pois.fittedvalues))
    nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
        start_params=pois.params
    )
    return CountGLM("negbin", np.asarray(nb.params), alpha)
