"""Rolling-origin folds, point/count metrics, and fold-aware block bootstrap for model comparison.

Fold semantics: a model is fit on rows whose *target* falls in the training window before the
fold origin and frozen there. Each test row is then forecast from its own origin (target - h),
using only data up to that origin, as an operational forecaster would in a historical replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import numpy.typing as npt
import pandas as pd

from metropulse.config import ResearchConfig

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Fold:
    name: str
    origin: date  # first test target date; the model sees no target on or after it
    train_start: date
    valid_start: date  # inner early-stopping window = [valid_start, origin)
    test_end: date  # inclusive

    def masks(self, target_date: pd.Series) -> dict[str, pd.Series]:
        return {
            "fit": (target_date >= self.train_start) & (target_date < self.valid_start),
            "valid": (target_date >= self.valid_start) & (target_date < self.origin),
            "train": (target_date >= self.train_start) & (target_date < self.origin),
            "test": (target_date >= self.origin) & (target_date <= self.test_end),
        }


def make_fold(name: str, origin: date, cfg: ResearchConfig, test_end: date | None = None) -> Fold:
    return Fold(
        name=name,
        origin=origin,
        train_start=origin - timedelta(days=cfg.train_window_days),
        valid_start=origin - timedelta(days=cfg.validation_days),
        test_end=test_end or origin + timedelta(days=cfg.fold_test_days - 1),
    )


def dev_folds(cfg: ResearchConfig, kind: str) -> list[Fold]:
    origins = {"tuning": cfg.tuning_origins, "selection": cfg.selection_origins,
               "ablation": cfg.ablation_origins}[kind]  # fmt: skip
    folds = [make_fold(f"{kind}_{o.isoformat()}", o, cfg) for o in origins]
    if any(f.test_end > cfg.dev_end for f in folds):  # explicit: asserts vanish under python -O
        raise ValueError("a development fold reaches into the final test period")
    return folds


def final_folds(cfg: ResearchConfig) -> dict[str, list[Fold]]:
    """`static`: one model frozen at dev_end, tested on the whole final period.
    `refit`: the same recipe refit at each refit origin (quarterly), each tested until the next."""
    start = cfg.dev_end + timedelta(days=1)
    static = [make_fold("final_static", start, cfg, test_end=cfg.final_end)]
    origins = [start, *cfg.refit_origins]
    ends = [o - timedelta(days=1) for o in origins[1:]] + [cfg.final_end]
    refit = [make_fold(f"final_refit_{o.isoformat()}", o, cfg, test_end=e)
             for o, e in zip(origins, ends, strict=True)]  # fmt: skip
    return {"static": static, "refit": refit}


def point_metrics(y: Array, pred: Array) -> dict[str, float]:
    """MAE, RMSE, WAPE (NaN when the actuals sum to 0), bias, mean Poisson deviance, and the share
    of rows where a zero forecast meets a positive actual (those dominate the floored deviance)."""
    e = pred - y
    total = float(np.sum(y))
    mu = np.maximum(pred, 1e-6)  # deviance needs a positive mean; zero forecasts are floored
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return {
        "n": float(len(y)),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(math.sqrt(np.mean(e**2))),
        "wape": float(np.sum(np.abs(e)) / total) if total > 0 else float("nan"),
        "bias": float(np.mean(e)),
        "poisson_deviance": float(np.mean(2 * (term - (y - mu)))),
        "zero_forecast_positive_share": float(np.mean((pred <= 0) & (y > 0))),
    }


def seasonal_scale(train: pd.DataFrame) -> pd.Series:
    """Per-zone in-sample MAE of the weekly seasonal-naive forecast over the training window
    (the MASE denominator). Zones whose scale is 0 have an undefined MASE."""
    d = (train["target"] - train["y_same_hour_last_week"]).abs()
    return d.groupby(train["zone"]).mean()


def mase_by_zone(df: pd.DataFrame, pred: str, scale: pd.Series) -> pd.Series:
    """Per-zone MASE; NaN where the scale is 0 or missing (undefined, not infinite)."""
    mae = (df[pred] - df["target"]).abs().groupby(df["zone"]).mean()
    s = scale.reindex(mae.index)
    return (mae / s.where(s > 0)).rename("mase")


def metrics_table(df: pd.DataFrame, preds: list[str], by: list[str] | None = None) -> pd.DataFrame:
    """Long table: one row per (group, model)."""
    rows = []
    groups = df.groupby(by, observed=True) if by else [((), df)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        y = part["target"].to_numpy(float)
        for p in preds:
            m = point_metrics(y, part[p].to_numpy(float))
            rows.append({**dict(zip(by or [], key, strict=True)), "model": p, **m})
    return pd.DataFrame(rows)


def daily_abs_error(df: pd.DataFrame, pred: str) -> pd.Series:
    return (df[pred] - df["target"]).abs().groupby([df["fold"], df["target_date"]]).sum()


def block_bootstrap(
    segments: list[npt.NDArray[np.int64]], block: int, reps: int, seed: int
) -> list[npt.NDArray[np.int64]]:
    """Circular moving-block resamples of day indices, drawn within each contiguous segment
    (fold) so no block spans two folds. Returns one index array per replicate.

    A segment no longer than one block (a slice with a few days per fold, such as near-holiday
    days) cannot be resampled within itself: a circular block over it always returns the same
    days, a zero-width interval. Such segments are resampled whole, as clusters, with
    replacement. Their draws come after the others, so resamples of full-length folds are
    unchanged from earlier versions (same random stream)."""
    rng = np.random.default_rng(seed)
    short = [seg for seg in segments if len(seg) <= block]
    out = []
    for _ in range(reps):
        idx = []
        for seg in segments:
            if len(seg) <= block:
                continue
            n = len(seg)
            starts = rng.integers(0, n, size=math.ceil(n / block))
            pos = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
            idx.append(seg[pos])  # same length as the segment
        if short:
            idx += [short[k] for k in rng.integers(0, len(short), size=len(short))]
        out.append(np.concatenate(idx) if idx else np.array([], dtype=np.int64))
    return out


def compare(
    df: pd.DataFrame, model: str, reference: str, block: int, reps: int, seed: int,
    family_alpha: float | None = None,
) -> dict[str, float]:  # fmt: skip
    """WAPE-style ratio sum|e_model| / sum|e_ref| with a block-bootstrap 95% interval over days.
    Ratio < 1 means `model` beats `reference`. Days are the resampling unit (errors within a day
    are strongly dependent across zones and hours); blocks keep week-scale dependence.
    `family_alpha` (Bonferroni: 0.05 / number of comparisons in the family) adds a simultaneous
    interval from the same resamples, so many comparisons do not inflate false discoveries."""
    a, b = daily_abs_error(df, model), daily_abs_error(df, reference)
    a, b = a.align(b, join="inner")
    folds = a.index.get_level_values(0)
    segments = [np.flatnonzero(folds == f) for f in pd.unique(folds)]
    av, bv = a.to_numpy(float), b.to_numpy(float)
    ratios = np.array(
        [av[i].sum() / bv[i].sum() for i in block_bootstrap(segments, block, reps, seed)]
    )
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    family: dict[str, float] = {}
    if family_alpha is not None:
        if reps * family_alpha / 2 < 10:
            raise ValueError(f"{reps} resamples cannot resolve a {family_alpha / 2:.2e} tail")
        flo, fhi = np.quantile(ratios, [family_alpha / 2, 1 - family_alpha / 2])
        family = {"family_alpha": family_alpha, "fw_ci_low": float(flo), "fw_ci_high": float(fhi),
                  "better_familywise": float(fhi < 1), "worse_familywise": float(flo > 1)}  # fmt: skip
    return {
        "ratio": float(av.sum() / bv.sum()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "days": float(len(av)),
        "better_with_95pct_confidence": float(hi < 1),
        "worse_with_95pct_confidence": float(lo > 1),
        **family,
    }
