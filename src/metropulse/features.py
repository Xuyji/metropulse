"""Point-in-time features on the zone x hour panel.

A row is (origin hour o, zone, horizon h) with target = trips at hour o + h. Every feature is a
function of panel values at hours <= o only, plus calendar facts about the target hour that are
known in advance (hour, weekday, federal holiday). Lags are wall-clock hours; across a DST change
"168 h ago" is the same wall-clock hour last week (167 or 169 physical hours).
Missing hours (status != ok) are NaN, never 0, both as targets (row dropped) and as inputs.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from metropulse.config import ModelConfig

WEEK = 168
FEATURES = [
    "zone", "borough", "horizon", "target_hour", "target_dow", "target_holiday",
    "y_origin", "y_origin_lag1", "y_roll24", "y_roll168", "missing_share24",
    "y_same_hour_last_week", "y_same_hour_4wk_mean", "city_origin", "wait_p50_origin",
]  # fmt: skip
CATEGORICAL = ["zone", "borough"]
WAIT_FEATURES = ["zone", "borough", "license", "target_hour", "target_dow", "target_holiday",
                 "y_origin", "y_roll24", "wait_p50_origin", "wait_p50_roll24", "city_origin"]  # fmt: skip
WAIT_CATEGORICAL = ["zone", "borough", "license"]
LICENSES = {"HV0003": 0, "HV0005": 1}  # anything else -> 2 ("other")
VOLUME_SEGMENTS = [(-np.inf, 1.0, "under_1_per_h"), (1.0, 10.0, "1_10_per_h"),
                   (10.0, 50.0, "10_50_per_h"), (50.0, np.inf, "over_50_per_h")]  # fmt: skip


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + month // 12, month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def us_federal_holidays(year: int) -> set[date]:
    """Federal holidays plus their observed weekday when they fall on a weekend."""
    fixed = [
        date(year, 1, 1),
        date(year, 6, 19),
        date(year, 7, 4),
        date(year, 11, 11),
        date(year, 12, 25),
    ]
    days = set(fixed) | {
        _nth_weekday(year, 1, 0, 3),  # MLK Day
        _nth_weekday(year, 2, 0, 3),  # Presidents' Day
        _last_weekday(year, 5, 0),  # Memorial Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 10, 0, 2),  # Columbus Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
    }
    for d in fixed:
        if d.weekday() == 5:
            days.add(d - timedelta(days=1))
        elif d.weekday() == 6:
            days.add(d + timedelta(days=1))
    return days


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """hours x zones matrix; non-ok hours become NaN."""
    vals = panel[column].where(panel["status"] == "ok")
    return panel.assign(_v=vals).pivot(index="hour", columns="zone", values="_v").sort_index()


def nanmedian_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Element-wise median ignoring NaN (all-NaN -> NaN). Baseline input, not a model feature."""
    stack = np.stack([f.to_numpy(dtype="float32") for f in frames])
    valid = ~np.isnan(stack)
    filled = np.where(valid, stack, np.inf)  # NaNs sort last
    filled.sort(axis=0)
    n = valid.sum(axis=0)
    lo = np.take_along_axis(filled, np.clip((n - 1) // 2, 0, None)[None], axis=0)[0]
    hi = np.take_along_axis(filled, np.clip(n // 2, 0, None)[None], axis=0)[0]
    med = np.where(n > 0, (lo + hi) / 2, np.nan)
    return pd.DataFrame(med, index=frames[0].index, columns=frames[0].columns)


def build_features(
    panel: pd.DataFrame, zones: pd.DataFrame, horizons: tuple[int, ...]
) -> pd.DataFrame:
    y = wide(panel, "trips").astype("float32")
    w50 = wide(panel, "wait_p50").astype("float32")
    hours = y.index
    roll24 = y.rolling(24, min_periods=1).mean()
    roll168 = y.rolling(WEEK, min_periods=1).mean()
    miss24 = y.isna().astype("float32").rolling(24, min_periods=1).mean()
    city = y.sum(axis=1, min_count=1)
    years = range(hours.min().year, hours.max().year + 2)
    holidays = {d for yr in years for d in us_federal_holidays(yr)}
    borough_codes = zones.set_index("LocationID")["Borough"].astype("category").cat.codes

    frames = []
    for h in horizons:
        if h > WEEK:
            raise ValueError("horizons above one week would need different seasonal lags")
        same_week = y.shift(WEEK - h)  # value at target - 168 h, which is <= origin
        four_week = (y.shift(WEEK - h) + y.shift(2 * WEEK - h) + y.shift(3 * WEEK - h)
                     + y.shift(4 * WEEK - h)) / 4  # fmt: skip
        cols: dict[str, pd.DataFrame] = {
            "y_origin": y,
            "y_origin_lag1": y.shift(1),
            "y_roll24": roll24,
            "y_roll168": roll168,
            "missing_share24": miss24,
            "y_same_hour_last_week": same_week,
            "y_same_hour_4wk_mean": four_week,
            "y_same_hour_4wk_median": nanmedian_frames(
                [y.shift(k * WEEK - h) for k in range(1, 5)]
            ),
            "wait_p50_origin": w50,
            "target": y.shift(-h),
        }
        long = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
        long.index.names = ["origin", "zone"]
        long = long.reset_index()
        long["horizon"] = h
        long["target_time"] = long["origin"] + np.timedelta64(h, "h")
        long["city_origin"] = long["origin"].map(city).astype("float32")
        frames.append(long)
    df: pd.DataFrame = pd.concat(frames, ignore_index=True)
    df["target_hour"] = df["target_time"].dt.hour.astype("int8")
    df["target_dow"] = df["target_time"].dt.dayofweek.astype("int8")
    df["target_holiday"] = df["target_time"].dt.date.isin(holidays).astype("int8")
    df["borough"] = df["zone"].map(borough_codes).astype("int16")
    df["target_date"] = df["target_time"].dt.date
    return df


def build_wait_features(
    panel: pd.DataFrame, zones: pd.DataFrame, waits: pd.DataFrame
) -> pd.DataFrame:
    """Features for trip-level wait time. The origin is the hour *before* the request hour, so
    every panel value used is complete before the request is made (no same-hour statistics)."""
    y, w50 = wide(panel, "trips"), wide(panel, "wait_p50")
    origin_vals = {
        "y_origin": y, "y_roll24": y.rolling(24, min_periods=1).mean(), "wait_p50_origin": w50,
        "wait_p50_roll24": w50.rolling(24, min_periods=1).mean(),
    }  # fmt: skip
    city = y.sum(axis=1, min_count=1)
    w = waits.copy()
    w["target_time"] = w["request_datetime"].dt.floor("h")
    w["origin"] = w["target_time"] - np.timedelta64(1, "h")
    keys = pd.MultiIndex.from_arrays([w["origin"], w["zone"]])
    for name, mat in origin_vals.items():
        w[name] = mat.stack(future_stack=True).reindex(keys).to_numpy()
    w["city_origin"] = w["origin"].map(city).to_numpy()
    years = range(w["target_time"].dt.year.min(), w["target_time"].dt.year.max() + 1)
    hol = {d for yr in years for d in us_federal_holidays(yr)}
    w["target_hour"] = w["target_time"].dt.hour
    w["target_dow"] = w["target_time"].dt.dayofweek
    w["target_holiday"] = w["target_time"].dt.date.isin(hol).astype(int)
    zinfo = zones.set_index("LocationID")
    w["borough"] = w["zone"].map(zinfo["Borough"].astype("category").cat.codes)
    w["borough_name"] = w["zone"].map(zinfo["Borough"])
    w["license"] = w["license"].map(LICENSES).fillna(2).astype(int)
    w["license_name"] = w["license"].map({**{v: k for k, v in LICENSES.items()}, 2: "other"})
    return w


def assign_split(target_date: pd.Series, cfg: ModelConfig) -> pd.Series:
    """train / calib / test by the target's local date (chronological, no overlap)."""
    split = np.where(target_date <= cfg.train_end, "train",
                     np.where(target_date <= cfg.calib_end, "calib", "test"))  # fmt: skip
    return pd.Series(split, index=target_date.index)


def volume_segment(df: pd.DataFrame) -> pd.Series:
    """Segment zones by mean hourly trips over the *training* split only."""
    mean = df.loc[df["split"] == "train"].groupby("zone")["target"].mean()
    labels = pd.Series("under_1_per_h", index=mean.index)
    for lo, hi, name in VOLUME_SEGMENTS:
        labels[(mean >= lo) & (mean < hi)] = name
    return df["zone"].map(labels).fillna("under_1_per_h")
