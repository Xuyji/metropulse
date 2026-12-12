"""Phase 3 estimators (ADR-0015): two-way fixed-effects DiD and event study with clustered and
wild-bootstrap inference, relative-magnitude pre-trend sensitivity, synthetic control with
placebo inference, interrupted time series, and the doubly robust DiD of Sant'Anna & Zhao.

All are plain numpy/pandas/statsmodels so every number can be traced. Fixed effects are removed
by alternating projections (method of Guimaraes & Portugal / reghdfe), not dummy matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

Z95 = float(stats.norm.ppf(0.975))


class Demeaner:
    """Residualises arrays on fixed effects by alternating projections. The group codes are
    computed once, so bootstrap draws can be re-residualised cheaply."""

    def __init__(self, df: pd.DataFrame, fe: list[str], weights: np.ndarray | None = None,
                 tol: float = 1e-10, max_iter: int = 1000) -> None:  # fmt: skip
        self.codes = [pd.factorize(df[f])[0] for f in fe]
        self.w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
        self.counts = [np.bincount(c, weights=self.w) for c in self.codes]  # weighted group sizes
        self.tol, self.max_iter = tol, max_iter

    def __call__(self, x: np.ndarray) -> np.ndarray:
        one = x.ndim == 1
        r = np.array(x, dtype=float, copy=True).reshape(len(x), -1)
        for _ in range(self.max_iter):
            before = r.copy()
            for c, n in zip(self.codes, self.counts, strict=True):
                for j in range(r.shape[1]):
                    r[:, j] -= (np.bincount(c, weights=self.w * r[:, j], minlength=n.size) / n)[c]
            if np.max(np.abs(r - before)) < self.tol * (1 + np.max(np.abs(r))):
                return r[:, 0] if one else r
        raise RuntimeError("fixed-effect demeaning did not converge")


def demean(df: pd.DataFrame, cols: list[str], fe: list[str]) -> np.ndarray:
    """Residualise `cols` on the fixed effects `fe`."""
    return Demeaner(df, fe)(df[cols].to_numpy(float))


def _cluster_meat(xe: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, int]:
    codes, g = pd.factorize(groups)
    s = np.zeros((len(g), xe.shape[1]))
    np.add.at(s, codes, xe)
    return s.T @ s, len(g)


def cluster_vcov(x: np.ndarray, e: np.ndarray, clusters: list[np.ndarray]) -> np.ndarray:
    """CR1 covariance; two cluster dimensions give the Cameron-Gelbach-Miller two-way form."""
    n, k = x.shape
    bread = np.linalg.inv(x.T @ x)
    xe = x * e[:, None]

    def one(groups: np.ndarray) -> np.ndarray:
        meat, g = _cluster_meat(xe, groups)
        return np.asarray(float(g / (g - 1) * (n - 1) / (n - k)) * bread @ meat @ bread)

    if len(clusters) == 1:
        return one(clusters[0])
    a, b = clusters
    both = pd.Series(a).astype(str).str.cat(pd.Series(b).astype(str), sep="|").to_numpy()
    v = one(a) + one(b) - one(both)
    w, q = np.linalg.eigh(v)  # two-way can be non-PSD in small samples: clip (CGM 2011)
    return np.asarray((q * np.clip(w, 0, None)) @ q.T)


@dataclass
class Fit:
    coef: pd.Series
    vcov: pd.DataFrame
    n: int
    clusters: int

    def table(self) -> pd.DataFrame:
        se = np.sqrt(np.diag(self.vcov))
        return pd.DataFrame({"coef": self.coef, "se": se, "ci_low": self.coef - Z95 * se,
                             "ci_high": self.coef + Z95 * se,
                             "p": 2 * stats.norm.sf(np.abs(self.coef / se))}, index=self.coef.index)  # fmt: skip


def twfe(df: pd.DataFrame, y: str, regressors: list[str], fe: list[str], cluster: list[str],
         weights: str | None = None) -> tuple[Fit, np.ndarray, np.ndarray, Demeaner]:  # fmt: skip
    """OLS of y on regressors after absorbing `fe`. Returns the fit and the residualised (y, X)."""
    wts = df[weights].to_numpy(float) if weights else None
    absorb = Demeaner(df, fe, wts)  # WLS with fixed effects: the means are weighted too
    r = absorb(df[[y, *regressors]].to_numpy(float))
    if wts is not None:
        r = r * np.sqrt(wts)[:, None]
    yy, xx = r[:, 0], r[:, 1:]
    rank = np.linalg.matrix_rank(xx)
    if rank < xx.shape[1]:  # lstsq would silently return one of infinitely many solutions
        raise ValueError(
            f"regressors are collinear with the fixed effects (rank {rank} < {xx.shape[1]})"
        )
    beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)
    e = yy - xx @ beta
    v = cluster_vcov(xx, e, [df[c].to_numpy() for c in cluster])
    fit = Fit(pd.Series(beta, index=regressors), pd.DataFrame(v, index=regressors, columns=regressors),
              len(df), int(df[cluster[0]].nunique()))  # fmt: skip
    return fit, yy, xx, absorb


def event_study(d: pd.DataFrame, y: str, treated: str, date: str, group: str, indicator_years: list[int],
                fe: list[str], cluster: list[str]) -> tuple[Fit, list[str], np.ndarray, np.ndarray, Demeaner]:  # fmt: skip
    """Year-over-year event study (ADR-0015 amendment 1). Seasonality is a group x month-of-year
    effect estimated from every year; treated x month indicators exist only for `indicator_years`,
    so every other year is the baseline. With 2024 as baseline, a 2025 coefficient is the change
    relative to the same month of 2024, and a 2023 coefficient is a placebo (parallel trends).
    One indicator per month of every year, by contrast, absorbs the seasonality itself."""
    d = d.copy()
    month = d[date].dt.to_period("M")
    d["_g_moy"] = d[group].astype(str) + "_" + d[date].dt.month.astype(str)
    names = []
    for m in sorted(month[month.dt.year.isin(indicator_years)].unique()):
        name = f"m_{m}"
        d[name] = d[treated].to_numpy(float) * (month == m).to_numpy()
        names.append(name)
    fit, yy, xx, absorb = twfe(d, y, names, [*fe, "_g_moy"], cluster)
    return fit, names, yy, xx, absorb


def wild_cluster_p(
    yy: np.ndarray,
    xx: np.ndarray,
    j: int,
    groups: np.ndarray,
    reps: int,
    seed: int,
    absorb: Demeaner,
) -> float:
    """Restricted wild cluster bootstrap (WCR, Rademacher) p-value for H0: beta_j = 0 (Cameron,
    Gelbach & Miller 2008). Sign flips by cluster break the residuals' orthogonality to the other
    fixed effects (e.g. dates), so every draw is re-residualised with `absorb` before the statistic."""
    codes, g = pd.factorize(groups, sort=True)  # draws map to clusters independently of row order
    others = np.delete(xx, j, axis=1)
    if others.shape[1]:
        b0, *_ = np.linalg.lstsq(others, yy, rcond=None)
        fitted0 = others @ b0
    else:
        fitted0 = np.zeros_like(yy)
    e0 = yy - fitted0

    def t_stat(yv: np.ndarray) -> float:
        b, *_ = np.linalg.lstsq(xx, yv, rcond=None)
        e = yv - xx @ b
        v = cluster_vcov(xx, e, [groups])
        return float(b[j] / np.sqrt(v[j, j]))

    t0 = t_stat(yy)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        s = rng.choice([-1.0, 1.0], size=len(g))[codes]
        hits += abs(t_stat(fitted0 + absorb(e0 * s))) >= abs(t0)
    return (hits + 1) / (reps + 1)


def wild_cluster_wald_p(yy: np.ndarray, xx: np.ndarray, idx: list[int], groups: np.ndarray,
                        reps: int, seed: int, absorb: Demeaner) -> float:  # fmt: skip
    """Restricted wild cluster bootstrap p-value for the joint H0: beta_idx = 0. The analytic
    cluster-robust Wald test over-rejects when the restrictions are many relative to clusters."""
    codes, g = pd.factorize(groups, sort=True)
    keep = [i for i in range(xx.shape[1]) if i not in idx]
    if keep:
        b0, *_ = np.linalg.lstsq(xx[:, keep], yy, rcond=None)
        fitted0 = xx[:, keep] @ b0
    else:
        fitted0 = np.zeros_like(yy)
    e0 = yy - fitted0

    def stat(yv: np.ndarray) -> float:
        b, *_ = np.linalg.lstsq(xx, yv, rcond=None)
        v = cluster_vcov(xx, yv - xx @ b, [groups])[np.ix_(idx, idx)]
        return float(b[idx] @ np.linalg.pinv(v) @ b[idx])

    w0 = stat(yy)
    rng = np.random.default_rng(seed)
    hits = sum(
        stat(fitted0 + absorb(e0 * rng.choice([-1.0, 1.0], size=len(g))[codes])) >= w0
        for _ in range(reps)
    )
    return (hits + 1) / (reps + 1)


def wald(fit: Fit, names: list[str]) -> dict[str, float]:
    """Joint test that the named coefficients are zero (cluster-robust, chi-square, and the
    F version with cluster degrees of freedom)."""
    b = fit.coef[names].to_numpy()
    v = fit.vcov.loc[names, names].to_numpy()
    chi2 = float(b @ np.linalg.pinv(v) @ b)
    q = len(names)
    f = chi2 / q
    return {"chi2": chi2, "df": q, "p_chi2": float(stats.chi2.sf(chi2, q)),
            "F": f, "p_F": float(stats.f.sf(f, q, max(fit.clusters - 1, 1)))}  # fmt: skip


def breakdown_m(post: float, post_se: float, pre: np.ndarray) -> float:
    """Relative-magnitudes sensitivity (Rambachan & Roth 2023, simplified to one post estimate):
    the smallest M for which allowing a post-period trend violation of M x the largest absolute
    pre-period deviation makes the 95% interval include 0. inf if the pre-period is exactly flat."""
    worst = float(np.max(np.abs(pre))) if len(pre) else 0.0
    gap = abs(post) - Z95 * post_se
    if gap <= 0:
        return 0.0
    return float("inf") if worst == 0 else gap / worst


# ---------------------------------------------------------------- synthetic control


def synth_weights(treated: np.ndarray, donors: np.ndarray) -> np.ndarray:
    """Non-negative donor weights summing to one that best reproduce the treated pre-period path.

    Solved as non-negative least squares with one heavily weighted extra row for the sum-to-one
    constraint (a standard reformulation of simplex-constrained least squares). NNLS is a
    finite active-set algorithm; SLSQP hit its iteration limit on the real 2023-2025 placebo
    units (ADR-0015 amendment 7). Same estimator and optimum."""
    j = donors.shape[1]
    lam = 1e3 * max(1.0, float(np.abs(donors).max())) * np.sqrt(len(treated))
    w, _ = optimize.nnls(np.vstack([donors, np.full(j, lam)]), np.r_[treated, lam], maxiter=50 * j)
    if not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-4:
        raise RuntimeError(f"synthetic control weights failed: sum {w.sum():.6f}")
    return np.asarray(w / w.sum())


def synth_control(
    panel: pd.DataFrame, treated: str, pre: np.ndarray, post: np.ndarray | None = None
) -> dict[str, Any]:
    """`panel`: time x units (treated column + donor columns). `pre`: boolean mask of fitting
    periods; `post`: periods scored as post-treatment (default: all others; pass it explicitly to
    leave out an announcement window). Returns the gap path, weights, and in-space placebo
    inference (Abadie, Diamond & Hainmueller 2010)."""
    post = ~pre if post is None else post
    donors = [c for c in panel.columns if c != treated]

    def run(unit: str, pool: list[str]) -> tuple[np.ndarray, np.ndarray]:
        y, d = panel[unit].to_numpy(float), panel[pool].to_numpy(float)
        w = synth_weights(y[pre], d[pre])
        return y - d @ w, w

    gap, w = run(treated, donors)

    def ratio(g: np.ndarray) -> float:
        return float(np.sqrt(np.mean(g[post] ** 2)) / np.sqrt(np.mean(g[pre] ** 2)))

    placebo = {u: ratio(run(u, [c for c in donors if c != u])[0]) for u in donors}
    r = ratio(gap)
    return {"gap": pd.Series(gap, index=panel.index), "weights": pd.Series(w, index=donors),
            "rmspe_ratio": r, "placebo_ratios": placebo,
            "p_value": (1 + sum(v >= r for v in placebo.values())) / (1 + len(placebo)),
            "pre_rmspe": float(np.sqrt(np.mean(gap[pre] ** 2))),
            "post_mean_gap": float(np.mean(gap[post]))}  # fmt: skip


# ---------------------------------------------------------------- interrupted time series


def its(series: pd.Series, start: pd.Timestamp, fourier: int = 3, lags: int = 8) -> pd.DataFrame:
    """Segmented regression on a weekly series: level and slope change at `start`, annual Fourier
    terms, Newey-West errors. Descriptive unless no other shock coincides with `start`."""
    import statsmodels.api as sm

    t = np.arange(len(series), dtype=float)
    post = (series.index >= start).astype(float)
    since = np.where(post > 0, t - t[post.argmax()], 0.0)
    doy = pd.DatetimeIndex(series.index).dayofyear.to_numpy() / 365.25
    cols = {"trend": t, "level_change": post, "slope_change": since}
    for k in range(1, fourier + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * doy)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * doy)
    x = sm.add_constant(pd.DataFrame(cols, index=series.index))
    res = sm.OLS(series.to_numpy(float), x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = res.conf_int()
    return pd.DataFrame(
        {"coef": res.params, "se": res.bse, "ci_low": ci[0], "ci_high": ci[1], "p": res.pvalues}
    )


# ---------------------------------------------------------------- doubly robust DiD


def dr_did(dy: np.ndarray, d: np.ndarray, x: np.ndarray, reps: int = 999, seed: int = 0,
           trim: float = 0.95) -> dict[str, Any]:  # fmt: skip
    """Sant'Anna & Zhao (2020) doubly robust DiD for panel data, with a logit propensity score and
    a linear outcome model for the untreated change. Overlap is diagnosed before anything else:
    `supported` is False when most treated units have p > trim or trimming drops half of them."""
    import statsmodels.api as sm

    xc = sm.add_constant(x, has_constant="add")

    def estimate(dy_: np.ndarray, d_: np.ndarray, x_: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            ps = sm.Logit(d_, x_).fit(disp=0, method="bfgs", maxiter=500).predict(x_)
        except (np.linalg.LinAlgError, ValueError):
            return float("nan"), np.full(len(d_), np.nan)
        ps = np.clip(ps, 1e-6, 1 - 1e-6)
        ctl = d_ == 0
        b, *_ = np.linalg.lstsq(x_[ctl], dy_[ctl], rcond=None)
        r = dy_ - x_ @ b
        w1 = d_ / d_.mean()
        w0 = ps * (1 - d_) / (1 - ps)
        w0 = w0 / w0.mean()
        return float(np.mean(w1 * r) - np.mean(w0 * r)), ps

    att, ps = estimate(dy, d, xc)
    treated_ps = ps[d == 1]
    high = float(np.mean(treated_ps > trim)) if np.isfinite(treated_ps).all() else 1.0
    keep = (ps <= trim) & (ps >= 1 - trim)
    dropped = float(1 - keep[d == 1].mean())
    supported = bool(np.isfinite(att) and high <= 0.5 and dropped <= 0.5)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        i = rng.integers(0, len(d), len(d))
        if 0 < d[i].sum() < len(i):
            boot.append(estimate(dy[i], d[i], xc[i])[0])
    b = np.array([v for v in boot if np.isfinite(v)])
    se = float(np.std(b, ddof=1)) if len(b) > 1 else float("nan")
    return {"att": att, "se": se, "ci_low": att - Z95 * se, "ci_high": att + Z95 * se,
            "treated_share_ps_above_trim": high, "treated_share_trimmed": dropped,
            "supported": supported, "naive_did": float(dy[d == 1].mean() - dy[d == 0].mean()),
            "bootstrap_reps_used": len(b)}  # fmt: skip
