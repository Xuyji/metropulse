"""Exploratory analysis on the *development period only* (target dates <= research.dev_end), so
no design choice is informed by the final test year."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from metropulse.config import Settings
from metropulse.features import VOLUME_SEGMENTS, wide


def dev_panel(panel: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    if settings.research is None:
        raise ValueError("profile has no research section")
    dev: pd.DataFrame = panel[panel["hour"].dt.date <= settings.research.dev_end]
    return dev


def eda_tables(panel: pd.DataFrame, zones: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    p = dev_panel(panel, settings)
    ok = p[p["status"] == "ok"].copy()
    zinfo = zones.set_index("LocationID")
    ok["borough"] = ok["zone"].map(zinfo["Borough"]).fillna("Unknown")
    ok["how"] = ok["hour"].dt.dayofweek * 24 + ok["hour"].dt.hour
    t: dict[str, Any] = {}

    city = ok.groupby("hour")["trips"].sum()
    t["monthly"] = (
        city.groupby(pd.DatetimeIndex(city.index).strftime("%Y-%m"))
        .agg(["sum", "mean"])
        .rename(columns={"sum": "trips", "mean": "mean_trips_per_hour"})
        .reset_index(names="month")
    )
    prof = ok.groupby(["borough", "how"])["trips"].sum().reset_index()
    prof["share_of_week"] = prof["trips"] / prof.groupby("borough")["trips"].transform("sum")
    t["hour_of_week_profile"] = prof

    z = ok.groupby("zone").agg(mean_trips_per_hour=("trips", "mean"), zero_hour_share=("trips", lambda s: float((s == 0).mean())),
                               total_trips=("trips", "sum"))  # fmt: skip
    z["borough"] = z.index.map(zinfo["Borough"].to_dict())
    z["segment"] = "under_1_per_h"
    for lo, hi, name in VOLUME_SEGMENTS:
        z.loc[(z["mean_trips_per_hour"] >= lo) & (z["mean_trips_per_hour"] < hi), "segment"] = name
    # Seasonality strength: share of each zone's hourly variance explained by its hour-of-week means.
    how_mean = ok.groupby(["zone", "how"])["trips"].transform("mean")
    resid_var = (ok["trips"] - how_mean).groupby(ok["zone"]).var()
    total_var = ok.groupby("zone")["trips"].var()
    z["hour_of_week_r2"] = 1 - resid_var / total_var.where(total_var > 0)
    # Overdispersion beyond the weekly pattern: Var(y - how mean) / mean(y). 1 = Poisson.
    z["dispersion_index"] = resid_var / z["mean_trips_per_hour"].where(z["mean_trips_per_hour"] > 0)
    t["zones"] = z.reset_index()
    t["segments"] = z.groupby("segment").agg(zones=("total_trips", "size"), trip_share=("total_trips", "sum"),
                                             median_zero_hour_share=("zero_hour_share", "median"),
                                             median_dispersion=("dispersion_index", "median"))  # fmt: skip
    t["segments"]["trip_share"] /= z["total_trips"].sum()
    t["segments"] = t["segments"].reset_index()
    t["boroughs"] = (
        ok.groupby("borough")["trips"]
        .sum()
        .div(ok["trips"].sum())
        .rename("trip_share")
        .reset_index()
    )

    city_series = city.reindex(pd.date_range(city.index.min(), city.index.max(), freq="h"))
    city_series = city_series.interpolate(limit=2)  # DST overlap hours only; documented
    lags = 24 * 14
    t["acf_city"] = pd.DataFrame({"lag": np.arange(lags + 1),
                                  "acf": acf(city_series.to_numpy(), nlags=lags, missing="conservative")})  # fmt: skip
    y = wide(p, "trips")
    active = z.index[z["mean_trips_per_hour"] >= 1]
    rows = []
    for zone in active:
        s = y[zone].to_numpy(dtype=float)
        a = acf(s, nlags=168, missing="conservative")
        rows.append({"zone": zone, "acf_1": a[1], "acf_24": a[24], "acf_168": a[168]})
    t["acf_zones"] = pd.DataFrame(rows)
    t["summary"] = {
        "dev_hours": int(p["hour"].nunique()),
        "dev_trips": int(ok["trips"].sum()),
        "missing_zone_hours": int((p["status"] == "no_data").sum()),
        "dst_zone_hours": int(p["status"].str.startswith("dst").sum()),
        "zones_mean_under_1_per_h": int((z["mean_trips_per_hour"] < 1).sum()),
        "zones_never_any_trip": int((z["total_trips"] == 0).sum()),
        "median_zone_hour_of_week_r2": float(z["hour_of_week_r2"].median()),
        "median_dispersion_index_active_zones": float(z.loc[active, "dispersion_index"].median()),
        "acf_city_lag24": float(t["acf_city"]["acf"].iloc[24]),
        "acf_city_lag168": float(t["acf_city"]["acf"].iloc[168]),
        "median_zone_acf_1": float(t["acf_zones"]["acf_1"].median()),
        "median_zone_acf_24": float(t["acf_zones"]["acf_24"].median()),
        "median_zone_acf_168": float(t["acf_zones"]["acf_168"].median()),
    }
    return t
