"""Geospatial Intelligence: zone choropleths, predicted volume, wait distributions, OD flows."""

from __future__ import annotations

import html
from datetime import datetime, time, timedelta

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from metropulse.ui.maps import VIEW, centroids, choropleth, quantile_bins
from metropulse.ui.theme import (
    MODEL_LABELS,
    SERIES,
    badge,
    get,
    load,
    page,
    pick,
    table_view,
    years_available,
)

page("Geospatial Intelligence", "Taxi-zone patterns: observed activity, 2025 forecasts against what happened, "
     "pickup waits, and where trips go.")  # fmt: skip

geo = load(lambda: get("/zones/geojson"), "zone geometry")
zones = load(lambda: get("/zones"), "zone list")
if not geo or not zones:
    st.stop()
zone_names = {
    int(z["zone_id"]): f"{z['zone']} ({z['borough']})"
    for z in zones["zones"]
    if z["zone_id"] <= 263
}

tab_hist, tab_pred, tab_wait, tab_od = st.tabs(["Historical activity", "Predicted volume",
                                                "Pickup wait times", "Origin-destination flows"])  # fmt: skip

with tab_hist:
    st.header("Historical activity")
    c1, c2 = st.columns([1, 2])
    years = years_available() or [2024]  # the stats call below reports any missing data
    year = c1.selectbox("Year", years, index=len(years) - 1)
    hour = c2.select_slider("Hour of day", options=["all", *range(24)], value="all")
    stats = load(
        lambda: get("/zones/stats", year=year, hour_of_day=None if hour == "all" else hour),
        "zone statistics",
    )
    if stats:
        badge("historical", stats["sources"])
        metric = st.radio(
            "Metric", ["Mean trips per hour", "Median pickup wait (min)"], horizontal=True
        )
        if metric.startswith("Mean"):
            vals = {s["zone_id"]: s["mean_trips_per_hour"] for s in stats["stats"]}
            choropleth(geo, vals, "Mean trips per hour")
        else:
            vals = {
                s["zone_id"]: (s["median_wait_seconds"] / 60 if s["median_wait_seconds"] else None)
                for s in stats["stats"]
            }
            choropleth(geo, vals, "Median wait (min)")

with tab_pred:
    st.header("Predicted vs actual volume")
    rng = load(lambda: get("/forecasts/range"), "forecast range")
    if rng:
        c1, c2, c3, c4 = st.columns(4)
        first, last = (
            datetime.fromisoformat(rng["start"]).date(),
            datetime.fromisoformat(rng["end"]).date(),
        )
        day = c1.date_input(
            "Date", value=min(first + timedelta(days=64), last), min_value=first, max_value=last
        )
        hr = c2.number_input("Hour", 0, 23, 18)
        horizon = c3.selectbox("Horizon", rng["horizons"], format_func=lambda h: f"{h} h ahead")
        model = c4.selectbox("Model", rng["models"], index=rng["models"].index("lgb_tuned"),
                             format_func=lambda m: MODEL_LABELS.get(m, m))  # fmt: skip
        ts = datetime.combine(day, time(int(hr)))
        snap = load(
            lambda: get(
                "/forecasts/snapshot", target_time=ts.isoformat(), horizon=horizon, model=model
            ),
            "forecast snapshot",
        )
        if snap:
            badge("forecast", snap["sources"])
            df = pd.DataFrame(snap["rows"])
            shared = quantile_bins([*df["predicted"], *df["actual"]])  # one colour scale for both
            left, right = st.columns(2)
            with left:
                st.subheader(f"Predicted, {MODEL_LABELS.get(model, model)}")
                choropleth(
                    geo,
                    dict(zip(df["zone_id"], df["predicted"], strict=True)),
                    "Predicted trips",
                    height=420,
                    edges=shared,
                )
            with right:
                st.subheader("Actual (observed)")
                choropleth(
                    geo,
                    dict(zip(df["zone_id"], df["actual"], strict=True)),
                    "Actual trips",
                    height=420,
                    edges=shared,
                )
            err = (df["predicted"] - df["actual"]).abs().sum() / max(df["actual"].sum(), 1)
            inside = ((df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])).mean()
            st.caption(f"This hour, citywide: WAPE {err:.1%}; {inside:.0%} of zones inside the 80% band "
                       "(band is for LightGBM tuned). One hour is a single draw, not a performance estimate.")  # fmt: skip

with tab_wait:
    st.header("Pickup wait-time distribution")
    zone = st.selectbox("Zone", list(zone_names), index=pick(list(zone_names), 161),
                        format_func=lambda z: zone_names[z], key="wait_zone")  # fmt: skip
    w = load(lambda: get(f"/waits/{zone}"), "wait-time distribution")
    if w:
        badge("historical", w["sources"])
        st.caption(w["note"])
        q = w["quantiles_seconds"]
        labels = {"p0.1": "P10", "p0.25": "P25", "p0.5": "Median", "p0.75": "P75", "p0.9": "P90"}
        for col, (key, lab) in zip(st.columns(5), labels.items(), strict=True):
            if key in q:
                col.metric(lab, f"{q[key] / 60:.1f} min")
        fig = go.Figure(go.Bar(x=list(range(60)), y=w["histogram_minutes"], marker_color=SERIES[0]))
        fig.update_layout(height=320, xaxis_title="Request to pickup (minutes)", yaxis_title="Trips in sample",
                          bargap=0.08)  # fmt: skip
        st.plotly_chart(fig, width="stretch")
        table_view(
            pd.DataFrame({"minutes": list(range(60)), "share": w["histogram_minutes"]}),
            "Wait-time distribution",
        )
        st.caption(f"{w['sample_trips']:,} sampled completed trips, 2023-2025.")

with tab_od:
    st.header("Origin-destination flows")
    origin = st.selectbox("Pickup zone", list(zone_names), index=pick(list(zone_names), 132),
                          format_func=lambda z: zone_names[z], key="od_zone")  # fmt: skip
    top = st.slider("Destinations shown", 5, 50, 20)
    flows = load(lambda: get("/od/flows", origin=origin, top=top), "origin-destination flows")
    if flows:
        badge("historical", flows["sources"])
        st.caption(flows["note"])
        fl = pd.DataFrame(flows["flows"])
        cen = centroids(geo)
        fl["src"] = fl["origin"].map(cen)
        fl["dst"] = fl["destination"].map(cen)
        fl = fl.dropna(subset=["src", "dst"])
        fl["src_lon"], fl["src_lat"] = zip(*fl["src"], strict=True)
        fl["dst_lon"], fl["dst_lat"] = zip(*fl["dst"], strict=True)
        fl["width"] = 1 + 9 * fl["trips"] / fl["trips"].max()
        fl["dest_name"] = fl["destination"].map(zone_names)
        fl["dest_html"] = fl["dest_name"].map(lambda s: html.escape(str(s)))  # tooltip renders HTML
        arcs = pdk.Layer("ArcLayer", fl.drop(columns=["src", "dst"]), get_source_position=["src_lon", "src_lat"],
                         get_target_position=["dst_lon", "dst_lat"], get_source_color=[37, 125, 224, 200],
                         get_target_color=[244, 114, 48, 200], get_width="width", pickable=True)  # fmt: skip
        base = pdk.Layer("GeoJsonLayer", geo, stroked=True, filled=True, get_fill_color=[240, 240, 240, 120],
                         get_line_color=[200, 200, 200, 180], line_width_min_pixels=0.5)  # fmt: skip
        st.pydeck_chart(pdk.Deck(layers=[base, arcs], initial_view_state=VIEW, map_style="light",
                                 tooltip={"html": "to <b>{dest_html}</b><br/>{trips} trips · median {median_minutes} min"}),
                        height=520)  # fmt: skip
        st.caption(
            "Arc colour runs from pickup (blue) to dropoff (orange); width scales with trips."
        )
        st.dataframe(fl[["dest_name", "trips", "median_minutes"]].rename(columns={"dest_name": "Destination",
                     "trips": "Trips", "median_minutes": "Median minutes"}), hide_index=True, width="stretch")  # fmt: skip
