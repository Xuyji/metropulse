"""Phase 6 data-quality monitors (ADR-0018): schema evolution, completeness, validity and
training-serving skew. Schema and skew are deterministic gates; completeness and validity
are scored against their calibration-period variability by the caller."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from metropulse.contracts import KNOWN_OPTIONAL, REQUIRED

WEEK = 168
SKEW_FEATURES = ["y_origin", "y_origin_lag1", "y_roll24", "y_roll168", "missing_share24",
                 "y_same_hour_last_week", "y_same_hour_4wk_mean", "y_same_hour_4wk_median",
                 "city_origin", "wait_p50_origin"]  # fmt: skip


def schema_report(files: dict[str, Path]) -> pd.DataFrame:
    """One row per month: required columns missing or of an incompatible type (gate), plus
    columns added, removed or retyped since the previous month (reported, not failed).
    Reads Parquet footers only."""
    rows, prev = [], None
    for month in sorted(files):
        schema = pq.read_schema(files[month])
        types = {f.name: f.type for f in schema}
        missing = [c for c in REQUIRED if c not in types]
        bad = [c for c, ok in REQUIRED.items() if c in types and not ok(types[c])]
        added: list[str] = sorted(set(types) - set(prev)) if prev is not None else []
        removed: list[str] = sorted(set(prev) - set(types)) if prev is not None else []
        retyped = sorted(c for c in set(types) & set(prev or {}) if str(types[c]) != str(prev[c]))  # type: ignore[index]
        rows.append({"month": month, "columns": len(types), "missing_required": ";".join(missing),
                     "incompatible_required": ";".join(bad), "added": ";".join(added),
                     "removed": ";".join(removed), "retyped": ";".join(retyped),
                     "unknown_new": ";".join(c for c in added if c not in KNOWN_OPTIONAL),
                     "gate_pass": not missing and not bad})  # fmt: skip
        prev = types
    return pd.DataFrame(rows)


def completeness(
    panel: pd.DataFrame, week_start: pd.Timestamp, expected: np.ndarray
) -> dict[str, float]:
    """For the week starting at week_start: share and count of expected zone-hours with data,
    zones that went silent, and empty citywide hours. Daylight-saving gap and overlap hours
    are not expected hours: they have no trips by construction (warehouse status dst_*)."""
    end = week_start + pd.Timedelta(days=7)
    wk = panel[(panel["hour"] >= week_start) & (panel["hour"] < end)]
    dst = set(wk.loc[wk["status"].str.startswith("dst_"), "hour"])
    hours = pd.DatetimeIndex(
        [h for h in pd.date_range(week_start, end, freq="h", inclusive="left") if h not in dst]
    )
    ok = wk[(wk["status"] == "ok") & wk["zone"].isin(expected) & wk["hour"].isin(hours)]
    by_hour = ok.groupby("hour").size().reindex(hours, fill_value=0)
    expected_hours = len(expected) * len(hours)
    return {"present_share": float(len(ok) / max(expected_hours, 1)),
            "missing_zone_hours": float(expected_hours - len(ok)),
            "silent_zones": float(len(set(expected) - set(ok["zone"]))),
            "empty_hours": float((by_hour == 0).sum())}  # fmt: skip


def validity_monthly(warehouse_run: dict[str, Any]) -> pd.DataFrame:
    """Monthly rejected-row rate and each flag's rate, from the warehouse run report."""
    m = pd.DataFrame(warehouse_run["monthly"])
    out = pd.DataFrame({"month": m["month"]})
    rej = [str(c) for c in m if str(c).startswith("rej_")]
    out["rejected_rate"] = m[rej].sum(axis=1) / m["input_rows"]
    for c in m.columns:
        if c not in ("month", "input_rows", "accepted_rows", *rej):
            out[f"{c}_rate"] = m[c] / m["input_rows"]
    return out


# ---------------------------------------------------------------- training-serving skew


def _wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """Own pivot (not features.wide): the point of the check is an independent path."""
    ok = panel[panel["status"] == "ok"]
    full = pd.date_range(panel["hour"].min(), panel["hour"].max(), freq="h")
    zones = sorted(panel["zone"].unique())
    # every zone, even one whose column is all NaN (a zone with trips but never a wait): callers
    # index the trip and wait matrices with the same column positions
    return ok.pivot_table(
        index="hour", columns="zone", values=column, aggfunc="first", dropna=False
    ).reindex(index=full, columns=zones)


def online_features(panel: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Recompute features for (origin, zone, horizon) rows one at a time from the history up
    to the origin, as an online service would. Returns SKEW_FEATURES per row."""
    y, w = _wide(panel, "trips"), _wide(panel, "wait_p50")
    yv, wv = y.to_numpy(float), w.to_numpy(float)
    pos = {t: i for i, t in enumerate(y.index)}
    col = {z: j for j, z in enumerate(y.columns)}
    out = []
    for o, z, h in pairs[["origin", "zone", "horizon"]].itertuples(index=False):
        i, j = pos[pd.Timestamp(o)], col[z]
        hist = yv[: i + 1, j]  # nothing after the origin

        def at(back: int, series: np.ndarray = hist) -> float:
            return float(series[-1 - back]) if back < len(series) else float("nan")

        def mean_last(n: int, series: np.ndarray = hist) -> float:
            win = series[-n:]
            return float(np.nanmean(win)) if np.isfinite(win).any() else float("nan")

        lags = [at(k * WEEK - h) for k in range(1, 5)]
        finite = [v for v in lags if np.isfinite(v)]
        city = yv[i]
        out.append({
            "y_origin": at(0), "y_origin_lag1": at(1), "y_roll24": mean_last(24), "y_roll168": mean_last(WEEK),
            "missing_share24": float(np.isnan(hist[-24:]).mean()),
            "y_same_hour_last_week": lags[0], "y_same_hour_4wk_mean": float(np.mean(lags)),
            "y_same_hour_4wk_median": float(np.median(finite)) if finite else float("nan"),
            "city_origin": float(np.nansum(city)) if np.isfinite(city).any() else float("nan"),
            "wait_p50_origin": float(wv[i, j]),
        })  # fmt: skip
    return pd.DataFrame(out, index=pairs.index)


def skew_report(batch: pd.DataFrame, online: pd.DataFrame) -> pd.DataFrame:
    """Per feature: rows compared and rows that differ beyond float32 rounding (NaN = NaN)."""
    rows = []
    for f in SKEW_FEATURES:
        a, b = batch[f].to_numpy(float), online[f].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-5, atol=1e-4)
        diff = ~(both_nan | close)
        rows.append({"feature": f, "compared": len(a), "mismatches": int(diff.sum()),
                     "max_abs_diff": float(np.nanmax(np.abs(a - b))) if (~both_nan).any() else 0.0})  # fmt: skip
    return pd.DataFrame(rows)
