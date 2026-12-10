"""Phase 4 interval methods, scores and anomaly detection (ADR-0016).

Every method maps (history, test) -> an (n, 7) matrix of quantiles at TAUS. `history` holds
out-of-sample rows already observed when the test rows are forecast: columns pred, target,
horizon, segment, zone, borough, regime, target_time. Only ACI also learns *within* the test
rows, and only from targets observed at least `horizon` hours before each forecast.

What each guarantee assumes is tabulated in ADR-0016; nothing here asserts a guarantee.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from metropulse.intervals import conformal_quantile, fix_crossing, interval_score, pinball

TAUS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
LEVELS = (0.5, 0.8, 0.95)  # central intervals: (0.25, 0.75), (0.1, 0.9), (0.025, 0.975)
PAIRS = {0.5: (2, 4), 0.8: (1, 5), 0.95: (0, 6)}  # column indices of each level's bounds
MIN_GROUP = 500
GEO_SHRINK = 2000.0
HALF_LIFE_DAYS = 28.0
Method = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


# ---------------------------------------------------------------- building blocks


def nb_dispersion(mu: np.ndarray, y: np.ndarray) -> float:
    """Method-of-moments NB2 dispersion: Var(y) = mu + alpha mu^2  ->  alpha >= 0."""
    num = float(np.sum((y - mu) ** 2 - mu))
    den = float(np.sum(mu**2))
    return max(num / den, 0.0) if den > 0 else 0.0


def dispersion_by(history: pd.DataFrame, key: str = "segment") -> dict[object, float]:
    mu = np.maximum(history["pred"].to_numpy(float), 1e-6)
    y = history["target"].to_numpy(float)
    g = history[key].to_numpy()
    return {k: nb_dispersion(mu[g == k], y[g == k]) for k in pd.unique(g)}


def nb_sd(rows: pd.DataFrame, alpha: dict[object, float]) -> np.ndarray:
    mu = np.maximum(rows["pred"].to_numpy(float), 0.0)
    a = rows["segment"].map(alpha).fillna(max(alpha.values(), default=0.0)).to_numpy(float)
    return np.asarray(
        np.sqrt(np.maximum(mu * (1 + a * mu), 1.0))
    )  # floor 1: a zone at zero still has width


def weighted_quantile(scores: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Conformal quantile under weights (Barber et al. 2023): the test point carries weight 1
    at +inf, so the result is +inf when the weighted calibration mass is too small."""
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    total = w.sum() + 1.0
    cum = np.cumsum(w) / total
    k = int(np.searchsorted(cum, level, side="left"))
    return float(s[k]) if k < len(s) else math.inf


def _symmetric(pred: np.ndarray, sd: np.ndarray, q: dict[float, np.ndarray]) -> np.ndarray:
    """Quantile matrix from a median and per-level half-widths q[level] * sd."""
    out = np.empty((len(pred), len(TAUS)))
    out[:, 3] = pred
    for lvl, (lo, hi) in PAIRS.items():
        out[:, lo] = pred - q[lvl] * sd
        out[:, hi] = pred + q[lvl] * sd
    return np.maximum(fix_crossing(out), 0.0)


def _scores(history: pd.DataFrame, alpha: dict[object, float]) -> np.ndarray:
    r = np.abs(history["target"].to_numpy(float) - history["pred"].to_numpy(float))
    return np.asarray(r / nb_sd(history, alpha))


def _finite(q: float, scores: np.ndarray) -> float:
    return float(scores.max()) if math.isinf(q) else q  # too few scores: the widest seen


# ---------------------------------------------------------------- methods


def static(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Incumbent (ADR-0012): empirical residual quantiles by horizon x volume segment."""
    r = history["target"].to_numpy(float) - history["pred"].to_numpy(float)
    keys = ["horizon", "segment"]
    grouped = pd.Series(r, index=pd.MultiIndex.from_frame(history[keys]))
    idx = pd.MultiIndex.from_frame(test[keys])
    pooled = np.quantile(r, TAUS)
    out = np.column_stack([
        grouped.groupby(level=[0, 1]).quantile(t).reindex(idx).fillna(pooled[i]).to_numpy(float)
        for i, t in enumerate(TAUS)
    ])  # fmt: skip
    return np.maximum(fix_crossing(test["pred"].to_numpy(float)[:, None] + out), 0.0)


def nb(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Negative binomial predictive distribution around the point forecast."""
    alpha = dispersion_by(history)
    mu = np.maximum(test["pred"].to_numpy(float), 1e-6)
    a = test["segment"].map(alpha).fillna(max(alpha.values(), default=0.0)).to_numpy(float)
    out = np.empty((len(test), len(TAUS)))
    pois = a < 1e-8
    for i, t in enumerate(TAUS):
        q = np.empty(len(test))
        q[pois] = stats.poisson.ppf(t, mu[pois])
        n = 1 / a[~pois]
        q[~pois] = stats.nbinom.ppf(t, n, n / (n + mu[~pois]))
        out[:, i] = q
    return out


def nb_conformal(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Normalised split conformal: score |r| / NB sd, one quantile per level."""
    alpha = dispersion_by(history)
    s = _scores(history, alpha)
    q = {lvl: np.full(len(test), _finite(conformal_quantile(s, 1 - lvl), s)) for lvl in LEVELS}
    return _symmetric(test["pred"].to_numpy(float), nb_sd(test, alpha), q)


def _mondrian(history: pd.DataFrame, test: pd.DataFrame, keys: list[str]) -> np.ndarray:
    alpha = dispersion_by(history)
    s = _scores(history, alpha)
    hk = history[keys].astype(str).agg("|".join, axis=1).to_numpy()
    tk = test[keys].astype(str).agg("|".join, axis=1)
    q: dict[float, np.ndarray] = {}
    for lvl in LEVELS:
        pooled = _finite(conformal_quantile(s, 1 - lvl), s)
        per = {}
        for k in tk.unique():
            g = s[hk == k]
            per[k] = _finite(conformal_quantile(g, 1 - lvl), g) if len(g) >= MIN_GROUP else pooled
        q[lvl] = tk.map(per).to_numpy(float)
    return _symmetric(test["pred"].to_numpy(float), nb_sd(test, alpha), q)


def regime(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Mondrian conformal by regime (known at the origin) x horizon; small groups use the pooled quantile."""
    return _mondrian(history, test, ["regime", "horizon"])


def geo(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Zone-level score quantiles shrunk to the borough level with weight n / (n + GEO_SHRINK)."""
    alpha = dispersion_by(history)
    s = _scores(history, alpha)
    hz, hb = history["zone"].to_numpy(), history["borough"].astype(str).to_numpy()
    q: dict[float, np.ndarray] = {}
    for lvl in LEVELS:
        pooled = _finite(conformal_quantile(s, 1 - lvl), s)
        boro = {
            b: _finite(conformal_quantile(s[hb == b], 1 - lvl), s[hb == b]) for b in pd.unique(hb)
        }
        zq, zn = {}, {}
        for z in test["zone"].unique():
            g = s[hz == z]
            zn[z] = len(g)
            zq[z] = _finite(conformal_quantile(g, 1 - lvl), g) if len(g) else 0.0
        n = test["zone"].map(zn).to_numpy(float)
        w = n / (n + GEO_SHRINK)
        b = test["borough"].astype(str).map(boro).fillna(pooled).to_numpy(float)
        q[lvl] = w * test["zone"].map(zq).to_numpy(float) + (1 - w) * b
    return _symmetric(test["pred"].to_numpy(float), nb_sd(test, alpha), q)


def weighted(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Non-exchangeable conformal: past scores weighted by exp(-age / 28 days), age measured
    from the first forecast target of the test block."""
    alpha = dispersion_by(history)
    s = _scores(history, alpha)
    age = (test["target_time"].min() - history["target_time"]).dt.total_seconds().to_numpy() / 86400
    w = np.exp(-np.maximum(age, 0) / HALF_LIFE_DAYS * math.log(2))
    q = {lvl: np.full(len(test), _finite(weighted_quantile(s, w, lvl), s)) for lvl in LEVELS}
    return _symmetric(test["pred"].to_numpy(float), nb_sd(test, alpha), q)


def order_statistic(sorted_scores: np.ndarray, level: float) -> float:
    """Conformal quantile of already-sorted scores in constant time: the ceil((n+1) level)-th
    smallest. Level <= 0 gives 0; beyond the data (level near or above 1) gives twice the
    largest score, a finite stand-in for the infinite interval conformal theory prescribes."""
    n = len(sorted_scores)
    if level <= 0:
        return 0.0
    k = math.ceil((n + 1) * level)
    return float(sorted_scores[-1]) * 2 if k > n else float(sorted_scores[k - 1])


class ACI:
    """Adaptive conformal inference (Gibbs & Candes 2021) on the normalised score, one online
    miscoverage level per (zone, horizon, nominal level). State persists across calls, so it can
    run month after month. A target's miss is fed back only once it has been observed: the
    interval for target t (issued at t - h) uses misses of targets <= t - h."""

    def __init__(self, gamma: float = 0.005) -> None:
        self.gamma = gamma
        self.state: dict[tuple[int, int, float], float] = {}
        self.pending: dict[tuple[int, int], list[tuple[pd.Timestamp, dict[float, bool]]]] = {}

    def __call__(self, history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        alpha = dispersion_by(history)
        s = np.sort(_scores(history, alpha))
        sd = nb_sd(test, alpha)
        pred = test["pred"].to_numpy(float)
        y = test["target"].to_numpy(float)
        half = {lvl: np.empty(len(test)) for lvl in LEVELS}
        order = np.lexsort(
            (test["target_time"].to_numpy(), test["horizon"].to_numpy(), test["zone"].to_numpy())
        )
        zone, hor, tt = (
            test["zone"].to_numpy(),
            test["horizon"].to_numpy(),
            test["target_time"].to_numpy(),
        )
        for i in order:
            key = (int(zone[i]), int(hor[i]))
            issued = tt[i] - np.timedelta64(int(hor[i]), "h")
            queue = self.pending.setdefault(key, [])
            while (
                queue and queue[0][0] <= issued
            ):  # misses observed by the time this forecast is issued
                _, seen = queue.pop(0)
                for lvl in LEVELS:
                    a = self.state.get((*key, lvl), 1 - lvl)
                    self.state[(*key, lvl)] = a + self.gamma * ((1 - lvl) - seen[lvl])
            missed: dict[float, bool] = {}
            for lvl in LEVELS:
                a = self.state.get((*key, lvl), 1 - lvl)
                level = 1.0 - a
                h = order_statistic(s, level)
                half[lvl][i] = h
                missed[lvl] = bool(abs(y[i] - pred[i]) > h * sd[i])
            queue.append((tt[i], missed))
        return _symmetric(pred, sd, {lvl: half[lvl] for lvl in LEVELS})


def cqr_from_quantiles(cal_q: np.ndarray, cal_y: np.ndarray, test_q: np.ndarray) -> np.ndarray:
    """CQR per level (Romano et al. 2019) on quantile-regression output: each level's pair is
    widened (or narrowed) by its conformal offset from the calibration month."""
    out = test_q.copy()
    for lvl, (lo, hi) in PAIRS.items():
        sc = np.maximum(cal_q[:, lo] - cal_y, cal_y - cal_q[:, hi])
        off = _finite(conformal_quantile(sc, 1 - lvl), sc)
        out[:, lo] -= off
        out[:, hi] += off
    return np.maximum(fix_crossing(out), 0.0)


METHODS: dict[str, Method] = {"static": static, "nb": nb, "nb_conformal": nb_conformal, "regime": regime,
                              "geo": geo, "weighted": weighted}  # fmt: skip


# ---------------------------------------------------------------- scores


def wis(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Weighted interval score (Bracher et al. 2021) over the median and the three central
    intervals: (|y - m| / 2 + sum_k alpha_k / 2 * IS_alpha_k) / (K + 1/2)."""
    total = 0.5 * np.abs(y - q[:, 3])
    for lvl, (lo, hi) in PAIRS.items():
        a = 1 - lvl
        total = total + a / 2 * interval_score(y, q[:, lo], q[:, hi], a)
    return np.asarray(total / (len(PAIRS) + 0.5))


def scores(y: np.ndarray, q: np.ndarray) -> pd.DataFrame:
    """Per-row metrics; aggregate with summarise()."""
    d = {"wis": wis(y, q), "pinball": np.mean([pinball(y, q[:, i], t) for i, t in enumerate(TAUS)], axis=0),
         "abs_err_median": np.abs(y - q[:, 3])}  # fmt: skip
    for lvl, (lo, hi) in PAIRS.items():
        d[f"cov_{int(lvl * 100)}"] = (y >= q[:, lo]) & (y <= q[:, hi])
        d[f"width_{int(lvl * 100)}"] = q[:, hi] - q[:, lo]
    return pd.DataFrame(d)


def summarise(s: pd.DataFrame) -> dict[str, float]:
    out = {k: float(s[k].mean()) for k in s.columns}
    out["calibration_error"] = float(
        np.mean([abs(out[f"cov_{int(lvl * 100)}"] - lvl) for lvl in LEVELS])
    )
    out["rows"] = float(len(s))
    return out


def zone_miscalibration(
    s: pd.DataFrame, zones: np.ndarray, band: tuple[float, float] = (0.75, 0.85)
) -> float:
    """Share of zones whose 80% coverage lies outside `band` (geographic calibration)."""
    cov = pd.Series(s["cov_80"].to_numpy(float)).groupby(zones).mean()
    return float(((cov < band[0]) | (cov > band[1])).mean())


def randomized_pit(
    y: np.ndarray, mu: np.ndarray, alpha: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Randomised PIT for the NB2 / Poisson predictive distribution (uniform if well specified)."""
    pois = alpha < 1e-8
    lo, hi = np.empty(len(y)), np.empty(len(y))
    lo[pois], hi[pois] = (
        stats.poisson.cdf(y[pois] - 1, mu[pois]),
        stats.poisson.cdf(y[pois], mu[pois]),
    )
    n = 1 / alpha[~pois]
    p = n / (n + mu[~pois])
    lo[~pois], hi[~pois] = stats.nbinom.cdf(y[~pois] - 1, n, p), stats.nbinom.cdf(y[~pois], n, p)
    return lo + rng.uniform(size=len(y)) * (hi - lo)


# ---------------------------------------------------------------- anomaly detection


def conformal_pvalues(history: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Two-sided conformal p-value of each test row under the normalised score:
    (1 + #{past scores >= score}) / (n + 1)."""
    alpha = dispersion_by(history)
    past = np.sort(_scores(history, alpha))
    sc = np.abs(test["target"].to_numpy(float) - test["pred"].to_numpy(float)) / nb_sd(test, alpha)
    ge = len(past) - np.searchsorted(past, sc, side="left")
    return np.asarray((1 + ge) / (len(past) + 1))


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = int(np.max(np.nonzero(passed)[0])) + 1 if passed.any() else 0
    out = np.zeros(m, bool)
    out[order[:k]] = True
    return out


def zone_day_flags(test: pd.DataFrame, p: np.ndarray, q: float = 0.05) -> pd.DataFrame:
    """Zone-day p-value = Bonferroni over its hours (min p x count), then BH across zones per day."""
    d = pd.DataFrame(
        {
            "zone": test["zone"].to_numpy(),
            "day": pd.to_datetime(test["target_time"]).dt.normalize(),
            "p": p,
        }
    )
    g = d.groupby(["day", "zone"])["p"].agg(["min", "size"]).reset_index()
    g["p_day"] = np.minimum(g["min"] * g["size"], 1.0)
    g["flag"] = False
    for _, idx in g.groupby("day").groups.items():
        g.loc[idx, "flag"] = benjamini_hochberg(g.loc[idx, "p_day"].to_numpy(), q)
    return g


def mad_flags(history: pd.DataFrame, test: pd.DataFrame, k: float = 3.0) -> np.ndarray:
    """Baseline detector without calibrated uncertainty: |residual| > k x the zone's median
    absolute residual."""
    r = (history["target"] - history["pred"]).abs()
    mad = r.groupby(history["zone"]).median()
    thr = test["zone"].map(mad).fillna(float(r.median())).to_numpy(float) * k
    return np.asarray(
        np.abs(test["target"].to_numpy(float) - test["pred"].to_numpy(float)) > np.maximum(thr, 1.0)
    )


def inject(
    test: pd.DataFrame, share: float, factors: tuple[float, ...], seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Simulated anomalies: multiply the realised count of a random `share` of rows by a factor.
    Returns the altered rows, the mask of injected rows and the factor used for each."""
    rng = np.random.default_rng(seed)
    hit = rng.uniform(size=len(test)) < share
    f = np.where(hit, rng.choice(factors, size=len(test)), 1.0)
    out = test.copy()
    out["target"] = np.round(out["target"].to_numpy(float) * f)
    return out, hit, f
