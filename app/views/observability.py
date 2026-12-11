"""ML Observability: drift, interval coverage, residual anomalies, data quality, versions, experiments."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from metropulse.ui.monitoring_view import render as render_monitoring
from metropulse.ui.theme import SEQ, SERIES, TEXT2, badge, get, load, page, table_view

page("ML Observability", "Monitoring replays (Phase 6 platform and the earlier pilot monitor), plus data quality "
     "and experiment history. Historical replay: no live traffic.")  # fmt: skip

st.header("Monitoring replay 2024-2025 (Phase 6)")
render_monitoring()

st.divider()
st.header("Pilot reliability monitor (historical benchmark)")
st.caption(
    "The earlier monitor with conventional thresholds, kept for comparison (docs/monitoring.md)."
)
h = load(lambda: get("/model-health"), "model health")
if not h:
    st.stop()
badge("evaluation", h["sources"])
st.caption(h["note"])

st.subheader("Model versions")
st.dataframe(pd.DataFrame(h["model_versions"]), hide_index=True, width="stretch")

weekly = pd.DataFrame(h["weekly"])
c1, c2 = st.columns(2)
with c1:
    st.subheader("Prediction interval coverage by week")
    fig = go.Figure(go.Scatter(x=weekly["window"], y=weekly["coverage"], mode="lines+markers",
                               line=dict(color=SERIES[0], width=2), name="Observed"))  # fmt: skip
    fig.add_hline(y=0.8, line_dash="dash", line_color=TEXT2, annotation_text="nominal 80%")
    fig.add_hrect(y0=0.75, y1=0.85, fillcolor="rgba(0,0,0,0.04)", line_width=0)
    fig.update_layout(
        height=320, yaxis_tickformat=".0%", yaxis_title="Coverage", xaxis_title="Week starting"
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Shaded band: the +/-5 point alert tolerance.")
with c2:
    st.subheader("Residual anomaly rate by week")
    fig = go.Figure(go.Bar(x=weekly["window"], y=weekly["anomaly_rate"], marker_color=SERIES[1]))
    fig.update_layout(
        height=320,
        yaxis_tickformat=".1%",
        yaxis_title="Share of forecasts flagged",
        xaxis_title="Week starting",
    )
    st.plotly_chart(fig, width="stretch")
    table_view(weekly, "Weekly coverage and anomaly rate")
    st.caption("Flag: actual outside the calibrated band by more than one band width.")

st.header("Feature drift (PSI vs training)")
drift = pd.DataFrame(h["drift"])
if not drift.empty:
    m = drift.pivot(index="feature", columns="window", values="psi")
    fig = px.imshow(m, color_continuous_scale=SEQ, aspect="auto", zmin=0, zmax=0.5,
                    labels=dict(color="PSI", x="Week starting", y=""))  # fmt: skip
    fig.update_layout(height=320, coloraxis_colorbar=dict(thickness=10, tickvals=[0, 0.1, 0.25, 0.5],
                                                          ticktext=["0", "0.10 warn", "0.25 alert", "0.5+"]))  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    table_view(drift, "PSI by feature and week")
    st.caption(
        "Rule of thumb: PSI > 0.10 warn, > 0.25 alert (a convention, not derived from this data)."
    )

c1, c2 = st.columns(2)
with c1:
    st.subheader("Alerts")
    if h["alerts"]:
        st.dataframe(pd.DataFrame(h["alerts"]), hide_index=True, width="stretch", height=300)
    else:
        st.info("No alerts in the monitored window.")
    st.subheader("Retraining triggers")
    if h["retrain_triggers"]:
        st.dataframe(pd.DataFrame(h["retrain_triggers"]), hide_index=True, width="stretch")
    else:
        st.info("No retraining trigger fired (no alert persisted for two consecutive weeks).")
with c2:
    st.subheader("Largest residual anomalies")
    an = pd.DataFrame(h["anomalies"])
    if not an.empty:
        st.dataframe(an[["target_time", "zone_name", "borough_name", "horizon", "target", "lower", "upper",
                         "anomaly_score"]].head(50), hide_index=True, width="stretch", height=420)  # fmt: skip
        st.caption("Candidates for review, not confirmed incidents.")

st.header("Data-quality violations by month")
dq = pd.DataFrame(h["data_quality"])
if not dq.empty:
    badge("historical")
    profile = st.selectbox("Warehouse run", sorted(dq["profile"].unique()))
    part = dq[dq["profile"] == profile].drop(columns="profile").set_index("month")
    rej = [c for c in part.columns if c.startswith("rej_")]
    flags = [c for c in part.columns if c not in ("input_rows", "accepted_rows", *rej)]
    view = st.radio("Show", ["Rejected (not counted)", "Flagged (counted)"], horizontal=True)
    cols = rej if view.startswith("Rejected") else flags
    st.dataframe(part[["input_rows", *cols]].style.format("{:,.0f}"), width="stretch")

st.header("Experiment history (MLflow)")
ex = pd.DataFrame(h["experiments"])
if ex.empty:
    st.info("No MLflow runs found (data/mlflow/mlflow.db). Research runs log there.")
else:
    kind = st.selectbox("Run type", ["all", "tune", "cv", "ablation", "final"])
    if kind != "all":
        ex = ex[ex["run"].str.startswith(kind)]
    st.dataframe(ex, hide_index=True, width="stretch", height=360)
