"""Hierarchical forecasting for Phase 1 (ADR-0013): zone -> borough -> city.

- `aggregate_panel` builds borough and city panels with the same schema as the zone panel, so
  the existing point-in-time feature code (features.build_features) applies unchanged.
- `summing_matrix` S maps the 263 zone series to all nodes, ordered [city, boroughs, zones].
- Reconciliation: y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat. W is either
  - MinT-shrink: a Schafer-Strimmer shrinkage of the residual covariance towards its diagonal,
    estimated on the fold's validation window (Wickramasuriya, Athanasopoulos & Hyndman, 2019), or
  - WLS-structural: diagonal, the number of zones under each node (needs no residuals).
  Bottom-up (summing the zone forecasts) is the reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_panel(
    panel: pd.DataFrame, zones: pd.DataFrame, level: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel of borough (or city) totals with the zone panel's columns; non-ok hours stay NaN.
    Returns the panel and a matching pseudo-zones table (LocationID, Borough, service_zone)."""
    borough = panel["zone"].map(zones.set_index("LocationID")["Borough"]).fillna("Unknown")
    if level == "borough":
        names = sorted(borough.unique())
        key = borough.map({b: i + 1 for i, b in enumerate(names)})
        table = pd.DataFrame({"LocationID": range(1, len(names) + 1), "Borough": names})
    elif level == "city":
        key = pd.Series(1, index=panel.index)
        table = pd.DataFrame({"LocationID": [1], "Borough": ["City"]})
    else:
        raise ValueError(f"unknown level {level!r}")
    status = panel.groupby("hour")["status"].first()  # missing-data status is citywide
    trips = panel.assign(_k=key.to_numpy()).groupby(["hour", "_k"])["trips"].sum(min_count=1)
    out = trips.rename("trips").reset_index().rename(columns={"_k": "zone"})
    out["status"] = out["hour"].map(status)
    out.loc[out["status"] != "ok", "trips"] = np.nan
    out["wait_p50"] = np.nan
    table["service_zone"] = "aggregate"
    return out[["zone", "hour", "status", "trips", "wait_p50"]], table


def summing_matrix(zone_borough: pd.Series, boroughs: list[str]) -> np.ndarray:
    """S with rows [city, boroughs in `boroughs` order, zones in `zone_borough` order]."""
    z = len(zone_borough)
    s = np.zeros((1 + len(boroughs) + z, z))
    s[0, :] = 1.0
    for i, b in enumerate(boroughs):
        s[1 + i, :] = (zone_borough.to_numpy() == b).astype(float)
    s[1 + len(boroughs) :, :] = np.eye(z)
    return s


def shrink_covariance(resid: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of the sample covariance towards its diagonal.
    resid: T x n residuals (rows with any NaN are dropped). Returns (W, lambda)."""
    e = resid[~np.isnan(resid).any(axis=1)]
    t = e.shape[0]
    if t < 3:
        raise ValueError("too few complete residual rows to estimate a covariance")
    e = e - e.mean(axis=0)
    sd = np.sqrt(np.maximum((e**2).mean(axis=0), floor))
    z = e / sd
    corr = z.T @ z / t
    # Var-hat(r_ij) = t / (t-1)^3 * sum_k (w_kij - w_bar_ij)^2 with w_kij = z_ki z_kj, computed
    # as t^2 / (t-1)^3 * (mean(w^2) - w_bar^2) without materializing an n x n x T array.
    z2 = z**2
    var_r = ((z2.T @ z2) / t - corr**2) * t**2 / (t - 1) ** 3
    off = ~np.eye(e.shape[1], dtype=bool)
    lam = float(np.clip(var_r[off].sum() / max((corr[off] ** 2).sum(), 1e-12), 0.0, 1.0))
    shrunk = lam * np.diag(np.diag(corr)) + (1 - lam) * corr
    cov = shrunk * np.outer(sd, sd)
    return cov + floor * np.eye(len(sd)), lam


def projection(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """P = S (S' W^-1 S)^-1 S' W^-1: maps base forecasts of every node to coherent ones."""
    w_inv = np.linalg.inv(w)
    return np.asarray(s @ np.linalg.solve(s.T @ w_inv @ s, s.T @ w_inv))


def wls_structural(s: np.ndarray) -> np.ndarray:
    return np.diag(s.sum(axis=1))
