"""Phase 6 (ADR-0018) monitoring statistics and data-derived thresholds.

Drift statistics compare a current sample with a reference sample. Thresholds are never fixed
constants: each statistic is standardised against its own calibration-period values, a signal
family is the maximum over its components, and the family threshold is the 1 - alpha quantile
of a Gumbel fit to the calibration-period maxima (alpha = the alert budget per window).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import stats

from metropulse.monitoring import psi

Arr = npt.NDArray[np.float64]
EULER = 0.5772156649015329


def _clean(a: Arr) -> Arr:
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]


def _binned(ref: Arr, cur: Arr, bins: int = 10) -> tuple[Arr, Arr]:
    """Reference-quantile bins (as PSI), with a small floor so logs stay finite."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        p = np.array([1.0, 0.0])
        q = np.array([np.mean(cur == ref[0]), np.mean(cur != ref[0])])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    eps = 1e-4
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return p / p.sum(), q / q.sum()


def js(ref: Arr, cur: Arr, bins: int = 10) -> float:
    """Jensen-Shannon divergence (base 2, in [0, 1]) on reference-quantile bins."""
    ref, cur = _clean(ref), _clean(cur)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    p, q = _binned(ref, cur, bins)
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def wasserstein(ref: Arr, cur: Arr) -> float:
    """Wasserstein-1 distance in units of the reference standard deviation."""
    ref, cur = _clean(ref), _clean(cur)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    return float(stats.wasserstein_distance(ref, cur) / max(float(np.std(ref)), 1e-9))


def ks(ref: Arr, cur: Arr) -> float:
    """Two-sample Kolmogorov-Smirnov statistic D (the p-value is not used, ADR-0018)."""
    ref, cur = _clean(ref), _clean(cur)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    return float(stats.ks_2samp(ref, cur).statistic)


STATISTICS: dict[str, Callable[[Arr, Arr], float]] = {
    "psi": lambda r, c: psi(np.asarray(r, float), np.asarray(c, float)),
    "js": js,
    "wasserstein": wasserstein,
    "ks": ks,
}


# ---------------------------------------------------------------- standardisation and thresholds


def robust_z(values: Arr, calibration: Arr, log: bool = False) -> Arr:
    """(value - calibration median) / (1.4826 x calibration MAD), optionally on log scale.
    A perfectly constant calibration series gets a tiny scale, so any departure stands out."""
    v, c = np.asarray(values, float), _clean(np.asarray(calibration, float))
    if log:
        v, c = np.log(np.maximum(v, 0) + 1e-9), np.log(np.maximum(c, 0) + 1e-9)
    if len(c) == 0:
        return np.full(v.shape, np.nan)
    med = float(np.median(c))
    scale = max(1.4826 * float(np.median(np.abs(c - med))), 1e-9)
    return np.asarray((v - med) / scale)


def gumbel_threshold(maxima: Arr, alpha: float) -> float:
    """1 - alpha quantile of a Gumbel (max) distribution fitted by the method of moments."""
    m = _clean(np.asarray(maxima, float))
    if len(m) < 2:
        raise ValueError("need at least two calibration maxima")
    beta = float(np.std(m, ddof=1)) * np.sqrt(6) / np.pi
    mu = float(np.mean(m)) - EULER * beta
    return float(mu - beta * np.log(-np.log(1 - alpha)))


# ---------------------------------------------------------------- change detection


def cusum_alarms(z: Arr, k: float, h: float) -> list[int]:
    """Two-sided CUSUM on a standardised series; restarts at zero after each alarm.
    NaN days add nothing. Returns the indices of alarms."""
    up = lo = 0.0
    out = []
    for i, x in enumerate(np.asarray(z, float)):
        if np.isnan(x):
            continue
        up, lo = max(0.0, up + x - k), max(0.0, lo - x - k)
        if up > h or lo > h:
            out.append(i)
            up = lo = 0.0
    return out


def cusum_path(z: Arr, k: float) -> tuple[Arr, Arr]:
    """Upper and lower CUSUM statistics without restarts (for charts and the change-point test)."""
    up, lo = np.zeros(len(z)), np.zeros(len(z))
    u = d = 0.0
    for i, x in enumerate(np.asarray(z, float)):
        if not np.isnan(x):
            u, d = max(0.0, u + x - k), max(0.0, d - x - k)
        up[i], lo[i] = u, d
    return up, lo


def _block_resample(z: Arr, length: int, block: int, rng: np.random.Generator) -> Arr:
    starts = rng.integers(0, len(z) - block + 1, size=-(-length // block))
    return np.concatenate([z[s : s + block] for s in starts])[:length]


def cusum_limit(calibration_z: Arr, k: float, target_arl: float, block: int = 7,
                length: int = 20_000, seed: int = 0) -> tuple[float, float]:  # fmt: skip
    """Smallest decision limit h whose in-control average run length (days between false
    alarms) reaches target_arl, estimated on a moving-block bootstrap of the calibration
    series, which keeps its autocorrelation. Returns (h, estimated ARL)."""
    z = _clean(np.asarray(calibration_z, float))
    if len(z) < 4 * block:
        raise ValueError("calibration series too short for a block bootstrap")
    series = _block_resample(z, length, block, np.random.default_rng(seed))
    for h in np.arange(0.5, 50.0, 0.25):
        n = len(cusum_alarms(series, k, float(h)))
        arl = length / n if n else float("inf")
        if arl >= target_arl:
            return float(h), float(arl)
    raise ValueError("no decision limit up to 50 reaches the target run length")


def changepoint_pvalue(z: Arr, block: int = 7, reps: int = 999, seed: int = 0) -> float:
    """Retrospective test of 'no change in mean': max |cumulative sum of deviations from the
    series mean| (the CUSUM change-point statistic, no allowance k), against permutations of
    whole blocks of the same series (blocks keep short-range dependence)."""
    x = _clean(np.asarray(z, float))
    n_blocks = len(x) // block
    if n_blocks < 4:
        return float("nan")
    x = x[: n_blocks * block]

    def stat(v: Arr) -> float:
        return float(np.max(np.abs(np.cumsum(v - v.mean()))))

    obs = stat(x)
    blocks = x.reshape(n_blocks, block)
    rng = np.random.default_rng(seed)
    hits = sum(int(stat(blocks[rng.permutation(n_blocks)].ravel()) >= obs) for _ in range(reps))
    return float((1 + hits) / (reps + 1))


def one_sided_p(values: Arr, mean: float, sd: float) -> Arr:
    """Normal upper-tail p-value of (value - mean) / sd."""
    return np.asarray(stats.norm.sf((np.asarray(values, float) - mean) / max(sd, 1e-12)))
