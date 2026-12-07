"""Interval mechanics: quantile crossing, conformalized quantile regression (CQR), metrics.

CQR (Romano, Patterson & Candes, 2019): on a calibration set *later in time than training*,
score s_i = max(lo_i - y_i, y_i - hi_i); widen both ends by the ceil((n+1)(1-alpha))/n empirical
quantile of s. Its coverage guarantee assumes exchangeable calibration and test points. Hourly
demand is autocorrelated and shifts over time, so the guarantee does NOT hold here; this project
reports observed coverage on the later test period instead of claiming the guarantee.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd

Array = npt.NDArray[np.float64]


class InvalidIntervalError(ValueError):
    pass


def crossing_mask(q: Array) -> npt.NDArray[np.bool_]:
    """Rows of an (n, k) quantile matrix whose columns are not non-decreasing."""
    return np.asarray((np.diff(q, axis=1) < 0).any(axis=1))


def fix_crossing(q: Array) -> Array:
    """Monotone rearrangement (sort each row); never worse in pinball loss (Chernozhukov et al. 2010)."""
    return np.sort(q, axis=1)


def validate(lo: Array, hi: Array) -> None:
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise InvalidIntervalError("interval bound is NaN or infinite")
    if (lo > hi).any():
        raise InvalidIntervalError(f"{int((lo > hi).sum())} intervals have lower > upper")


def conformal_quantile(scores: Array, alpha: float) -> float:
    """Finite-sample CQR correction; +inf when the calibration set is too small for 1 - alpha."""
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration set")
    level = math.ceil((n + 1) * (1 - alpha)) / n
    # inverted_cdf at k/n is exactly the k-th smallest score ("higher" would give the (k+1)-th).
    return math.inf if level > 1 else float(np.quantile(scores, level, method="inverted_cdf"))


def cqr_offsets(
    y: Array, lo: Array, hi: Array, alpha: float, groups: pd.Series | None = None
) -> dict[object, float]:
    """Per-group CQR offsets (one global group when groups is None). A group too small for the
    requested level (offset would be +inf) falls back to the global offset."""
    scores = np.maximum(lo - y, y - hi)
    glob = conformal_quantile(scores, alpha)
    if groups is None:
        return {None: glob}
    g = groups.to_numpy()
    out = {k: conformal_quantile(scores[g == k], alpha) for k in pd.unique(g)}
    return {k: (glob if math.isinf(v) else v) for k, v in out.items()}


def apply_offsets(
    q: Array, offsets: dict[object, float], groups: pd.Series | None = None, floor: float = 0.0
) -> Array:
    """Widen (or narrow, for negative offsets) lower/upper columns; keep median; re-sort; floor."""
    if groups is None:
        off = np.full(len(q), offsets[None])
    else:
        # Groups unseen in calibration get the widest offset seen (conservative).
        widest = max(offsets.values())
        off = groups.map(offsets).fillna(widest).to_numpy(dtype=float)
    out = q.copy()
    out[:, 0] -= off
    out[:, -1] += off
    return np.maximum(fix_crossing(out), floor)


def pinball(y: Array, pred: Array, tau: float) -> Array:
    d = y - pred
    return np.maximum(tau * d, (tau - 1) * d)


def interval_score(y: Array, lo: Array, hi: Array, alpha: float) -> Array:
    """Winkler/Gneiting-Raftery interval score: width plus 2/alpha times any miss (lower is better)."""
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def evaluate(
    df: pd.DataFrame, q: Array, quantiles: tuple[float, float, float], by: list[str] | None = None
) -> pd.DataFrame:
    """Reliability metrics overall or per slice. q columns are (lower, median, upper)."""
    alpha = 1 - (quantiles[2] - quantiles[0])
    y = df["target"].to_numpy(dtype=float)
    m = pd.DataFrame({
        "covered": (y >= q[:, 0]) & (y <= q[:, 2]),
        "below": y < q[:, 0],
        "above": y > q[:, 2],
        "width": q[:, 2] - q[:, 0],
        "interval_score": interval_score(y, q[:, 0], q[:, 2], alpha),
        "pinball_mean": sum(pinball(y, q[:, i], t) for i, t in enumerate(quantiles)) / 3,
        "abs_err_median": np.abs(y - q[:, 1]),
        "target": y,
    }, index=df.index)  # fmt: skip
    keys = [df[c] for c in by] if by else [pd.Series("all", index=df.index, name="slice")]
    out = m.groupby(keys, observed=True).agg(
        n=("covered", "size"), coverage=("covered", "mean"), below=("below", "mean"),
        above=("above", "mean"), mean_width=("width", "mean"),
        interval_score=("interval_score", "mean"), pinball=("pinball_mean", "mean"),
        mae=("abs_err_median", "mean"), mean_target=("target", "mean"),
    )  # fmt: skip
    out["nominal"] = 1 - alpha
    out["coverage_gap"] = out["coverage"] - out["nominal"]
    return out.reset_index()
