"""Phase 6 (ADR-0018) monitoring statistics and data-derived thresholds.

Drift statistics compare a current sample with a reference sample. Thresholds are never fixed
constants: each statistic is standardised against its own calibration-period values, a signal
family is the maximum over its components, and the family threshold is the 1 - alpha quantile
of a generalised extreme-value fit (L-moments) to the calibration-period maxima, with
far-out calibration weeks capped (alpha = the alert budget per window).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import stats
from scipy.special import gamma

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


def robust_z(values: Arr, calibration: Arr, log: bool = False, floor: float = 1e-9) -> Arr:
    """(value - calibration median) / scale, optionally on log scale. The scale is 1.4826 x the
    calibration MAD; if the MAD is 0 (a component that is almost always the same, such as a
    missing share that is non-zero only in daylight-saving weeks) the standard deviation; if
    that is 0 too, `floor`, the smallest change the component can show (its resolution).
    A zero scale would turn one past blip into an infinite z and blind the whole family."""
    v, c = np.asarray(values, float), _clean(np.asarray(calibration, float))
    if log:
        v, c = np.log(np.maximum(v, 0) + 1e-9), np.log(np.maximum(c, 0) + 1e-9)
    if len(c) == 0:
        return np.full(v.shape, np.nan)
    med = float(np.median(c))
    mad = 1.4826 * float(np.median(np.abs(c - med)))
    sd = float(np.std(c, ddof=1)) if len(c) > 1 else 0.0
    scale = max(mad if mad > 0 else sd, floor)
    return np.asarray((v - med) / scale)


def family_threshold(maxima: Arr, alpha: float) -> tuple[float, int]:
    """Alert threshold for a family: calibration maxima beyond Tukey's far-out fence
    (Q3 + 3 IQR) are capped at the fence, then a GEV is fitted by L-moments (gev_threshold).
    Returns (threshold, number of calibration windows capped).

    Simulated over 300 calibrations of 43 weeks (ADR-0018 amendment 3): realised false-alert
    rate 4.4-4.7% (light-tailed maxima), 5.2% (t4), 5.7% (log-normal) and 5.8% (t3) against
    a 3.85% budget, i.e. 1.15-1.5x; one 15-sd calibration week raises the threshold by about 15% (78% without the
    fence). No fit from 43 weeks is both exactly calibrated and outlier-proof."""
    x = _clean(np.asarray(maxima, float))
    if len(x) < 4:
        raise ValueError("need at least four calibration maxima")
    q1, q3 = np.quantile(x, [0.25, 0.75])
    fence = q3 + 3 * (q3 - q1)
    return gev_threshold(np.minimum(x, fence), alpha), int((x > fence).sum())


def gev_threshold(maxima: Arr, alpha: float) -> float:
    """1 - alpha quantile of a generalised extreme-value distribution fitted to the calibration
    maxima by L-moments (Hosking 1990; shape bounded to |k| <= 0.5 for small samples).

    Why not a Gumbel: a Gumbel fixes the tail shape. Fitted to quartiles it was robust but,
    averaged over simulated 43-week calibrations, gave 6.8% false alerts against a 3.85%
    budget when the maxima are heavy-tailed; fitted by moments, one extreme week raised the
    threshold by 14 units. L-moments estimate the shape and are far less outlier-sensitive
    than moments: 4.2-5.1% across light and heavy tails (ADR-0018 amendment 3)."""
    x = np.sort(_clean(np.asarray(maxima, float)))
    n = len(x)
    if n < 4:
        raise ValueError("need at least four calibration maxima")
    j = np.arange(n)
    b0 = float(x.mean())
    b1 = float(np.sum(j / (n - 1) * x) / n)
    b2 = float(np.sum(j * (j - 1) / ((n - 1) * (n - 2)) * x) / n)
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    y = -np.log(1 - alpha)  # the threshold's Gumbel-reduced variate
    if l2 <= 0:  # every calibration maximum equal: no spread to extrapolate from
        return float(l1)
    c = 2 / (3 + l3 / l2) - np.log(2) / np.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:  # Gumbel limit
        a = l2 / np.log(2)
        return float(l1 - EULER * a - a * np.log(y))
    a = l2 * k / ((1 - 2.0**-k) * gamma(1 + k))
    xi = l1 - a * (1 - gamma(1 + k)) / k
    return float(xi + a / k * (1 - y**k))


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


def cusum_path(z: Arr, k: float, h: float) -> Arr:
    """max(upper, lower) CUSUM statistic day by day, restarting at zero after each alarm
    exactly as cusum_alarms does, so a chart of it shows the statistic that alarms."""
    path = np.zeros(len(z))
    up = lo = 0.0
    for i, x in enumerate(np.asarray(z, float)):
        if not np.isnan(x):
            up, lo = max(0.0, up + x - k), max(0.0, lo - x - k)
        path[i] = max(up, lo)
        if up > h or lo > h:
            up = lo = 0.0
    return path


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
