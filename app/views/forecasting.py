"""Forecasting Lab: model comparisons, forecasts vs actuals with intervals, geographic error."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from metropulse.ui.maps import choropleth
from metropulse.ui.phases_view import phase1_section, phase2_section, phase4_section
from metropulse.ui.theme import (
    MODEL_LABELS,
    SERIES,
    TEXT2,
    badge,
    get,
    load,
    page,
    pick,
    table_view,
)

page("Forecasting Lab", "Direct 1, 6 and 24 hour forecasts per zone. Models were tuned and selected on 2024 "
     "folds; 2025 was scored once.")  # fmt: skip

tab_cmp, tab_ts, tab_geo = st.tabs(["Model comparison", "Forecast vs actual", "Geographic error"])

with tab_cmp:
    st.header("Model comparison")
    stage = st.segmented_control("Evaluation set", ["final", "cv"], default="final",
                                 format_func=lambda s: "Final test 2025" if s == "final" else "Rolling-origin CV 2024") or "final"  # fmt: skip
    comps = load(lambda: get(f"/metrics/tables/{stage}_comparisons"), "model comparisons")
    horiz = load(lambda: get(f"/metrics/tables/{stage}_horizon"), "accuracy by horizon")
    if horiz:
        badge("evaluation", horiz["sources"])
        h = pd.DataFrame(horiz["rows"])
        t = h.pivot(index="model", columns="horizon", values="wape")
        t.index = [MODEL_LABELS.get(m, m) for m in t.index]
        t.columns = [f"WAPE {c} h" for c in t.columns]
        st.dataframe(t.sort_values(t.columns[0]).style.format("{:.1%}"), width="stretch")
    if comps:
        ref = st.selectbox("Reference model", ["seasonal_naive", "hist_median_4wk", "negbin_glm", "lgb_tuned"],
                           format_func=lambda m: MODEL_LABELS.get(m, m))  # fmt: skip
        c = pd.DataFrame(comps["rows"])
        c = c[(c["reference"] == ref) & (c["horizon"].astype(str) != "all")]
        if c.empty:
            st.info("No comparisons recorded against that reference for this evaluation set.")
        else:
            fig = go.Figure()
            for i, hz in enumerate(sorted(c["horizon"].astype(int).unique())):
                part = c[c["horizon"].astype(int) == hz]
                fig.add_trace(go.Scatter(x=part["ratio"], y=[MODEL_LABELS.get(m, m) for m in part["model"]],
                                         mode="markers", name=f"{hz} h ahead", marker=dict(size=9, color=SERIES[i]),
                                         error_x=dict(type="data", symmetric=False, array=part["ci_high"] - part["ratio"],
                                                      arrayminus=part["ratio"] - part["ci_low"], thickness=1.5)))  # fmt: skip
            fig.add_vline(x=1, line_color=TEXT2, line_width=1)
            fig.update_layout(height=60 + 46 * c["model"].nunique(), xaxis_title=f"Summed absolute error relative to "
                              f"{MODEL_LABELS.get(ref, ref)} (< 1 is better; bars: 95% block bootstrap)")  # fmt: skip
            st.plotly_chart(fig, width="stretch")
            table_view(c, "Ratios and intervals")

with tab_ts:
    st.header("Forecast vs actual")
    rng = load(lambda: get("/forecasts/range"), "forecast range")
    zones = load(lambda: get("/zones"), "zone list")
    if rng and zones:
        names = {
            z["zone_id"]: f"{z['zone']} ({z['borough']})"
            for z in zones["zones"]
            if z["zone_id"] <= 263
        }
        c1, c2, c3 = st.columns([2, 1, 1])
        zone = c1.selectbox(
            "Zone", list(names), index=pick(list(names), 161), format_func=lambda z: names[z]
        )
        horizon = c2.selectbox(
            "Horizon", rng["horizons"], format_func=lambda h: f"{h} h ahead", key="ts_h"
        )
        lo = datetime.fromisoformat(rng["start"]).date()
        hi = datetime.fromisoformat(rng["end"]).date()
        start = c3.date_input(
            "Week starting",
            value=min(lo + timedelta(days=61), max(lo, hi - timedelta(days=7))),
            min_value=lo,
            max_value=max(lo, hi - timedelta(days=7)),
        )
        models = st.multiselect("Models", rng["models"], default=["seasonal_naive", "lgb_tuned"],
                                format_func=lambda m: MODEL_LABELS.get(m, m))  # fmt: skip
        fc = load(lambda: get("/forecasts", zone_id=zone, horizon=horizon, start=f"{start}T00:00",
                              end=f"{start + timedelta(days=7)}T00:00"), "forecasts")  # fmt: skip
        if fc:
            badge("forecast", fc["sources"])
            st.caption(fc["note"])
            df = pd.DataFrame([{"t": p["target_time"], "actual": p["actual"], "lo": p["lower"], "hi": p["upper"],
                                **p["predictions"]} for p in fc["points"]])  # fmt: skip
            df["t"] = pd.to_datetime(df["t"])
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["t"], y=df["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"
                )
            )
            fig.add_trace(go.Scatter(x=df["t"], y=df["lo"], line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(37,125,224,0.24)", name="80% band (LightGBM tuned)"))  # fmt: skip
            fig.add_trace(
                go.Scatter(
                    x=df["t"], y=df["actual"], name="Actual", line=dict(color="#191919", width=2)
                )
            )
            for i, m in enumerate(models):
                fig.add_trace(go.Scatter(x=df["t"], y=df[m], name=MODEL_LABELS.get(m, m),
                                         line=dict(color=SERIES[(i + 1) % len(SERIES)], width=1.6)))  # fmt: skip
            fig.update_layout(
                height=420, yaxis_title="Completed trips per hour", hovermode="x unified"
            )
            st.plotly_chart(fig, width="stretch")
            table_view(df, "Forecast, actual and band")
            inside = ((df["actual"] >= df["lo"]) & (df["actual"] <= df["hi"])).mean()
            st.caption(
                f"This week in this zone: {inside:.0%} of hours inside the band (nominal 80%)."
            )

with tab_geo:
    st.header("Geographic error")
    model = st.selectbox("Model", ["lgb_tuned", "negbin_glm", "hist_median_4wk", "seasonal_naive"],
                         format_func=lambda m: MODEL_LABELS.get(m, m), key="geo_model")  # fmt: skip
    zt = load(lambda: get("/metrics/tables/final_zone"), "zone errors")
    geo = load(lambda: get("/zones/geojson"), "zone geometry")
    if zt and geo:
        badge("evaluation", zt["sources"])
        z = pd.DataFrame(zt["rows"])
        z = z[z["model"] == model]
        metric = st.radio("Error metric", ["WAPE", "MAE (trips/hour)"], horizontal=True)
        col, fmt = ("wape", "{:.1%}") if metric == "WAPE" else ("mae", "{:,.2f}")
        vals = {int(r["zone"]): r[col] for r in z.to_dict("records")}
        choropleth(geo, vals, metric, fmt=fmt)
        st.caption("WAPE is unstable in near-empty zones (e.g. EWR): small absolute errors become huge ratios. "
                   "Compare with MAE.")  # fmt: skip
        b = load(lambda: get("/metrics/tables/final_borough"), "borough errors")
        if b:
            bd = pd.DataFrame(b["rows"])
            bd = bd[bd["model"] == model][["borough_name", "n", "mae", "wape"]].rename(
                columns={"borough_name": "Borough", "n": "Forecasts", "mae": "MAE", "wape": "WAPE"})  # fmt: skip
            st.dataframe(bd.style.format({"MAE": "{:.2f}", "WAPE": "{:.1%}", "Forecasts": "{:,.0f}"}),
                         hide_index=True, width="stretch")  # fmt: skip


phase1_section()
phase2_section()
phase4_section()
