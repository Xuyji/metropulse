"""Phase 6 monitoring section of the ML Observability page (ADR-0018). Reads `GET /monitoring`."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from metropulse.ui.theme import SERIES, TEXT2, badge, get, load, table_view

FAMILY_LABELS = {"feature_drift": "Feature drift", "feature_missingness": "Feature missingness",
                 "prediction_drift": "Prediction drift",
                 "concept_drift": "Concept drift (CUSUM)", "coverage": "Interval coverage",
                 "completeness": "Data completeness"}  # fmt: skip


def _calibration_line(fig: go.Figure, x: Any) -> None:
    fig.add_vline(x=x, line_dash="dot", line_color=TEXT2)
    # one label on each side of the line, above the plot, so neither collides with the bars
    for text, anchor in (("← calibration", "right"), ("evaluation →", "left")):
        fig.add_annotation(x=x, y=1.0, yref="paper", yanchor="bottom", xanchor=anchor, xshift=-4 if anchor == "right" else 4,
                           text=text, showarrow=False, font=dict(color=TEXT2, size=11))  # fmt: skip
    fig.update_layout(margin=dict(t=max(fig.layout.margin.t or 0, 28)))


def render() -> None:
    m = load(lambda: get("/monitoring"), "the Phase 6 monitoring replay")
    if not m:
        return
    s = m["summary"]
    badge("evaluation", m["sources"])
    st.caption(m["note"])

    st.subheader("Alerts by family and week")
    tl = pd.DataFrame(m["timeline"])
    if not tl.empty:
        tl["window"] = pd.to_datetime(tl["window"])
        grid = tl.pivot_table(
            index="family", columns="window", values="alert", aggfunc="max"
        ).astype(float)
        grid.index = [FAMILY_LABELS.get(f, f) for f in grid.index]
        fig = go.Figure(go.Heatmap(z=grid.to_numpy(), x=grid.columns, y=grid.index, zmin=0, zmax=1,
                                   colorscale=[[0, "#f3f4f6"], [1, SERIES[7]]], showscale=False,
                                   hovertemplate="%{y}<br>week of %{x|%Y-%m-%d}<br>alert: %{z}<extra></extra>",
                                   xgap=2, ygap=2))  # fmt: skip
        first_eval = tl.loc[tl["phase"] == "evaluation", "window"].min()
        _calibration_line(fig, first_eval)
        fig.update_layout(height=260, margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
        table_view(tl, "Alerts by family and week")
        rates = pd.DataFrame(s["alert_rates"]).T.rename(index=FAMILY_LABELS)
        st.caption(f"Budget: one false alert per 26 weeks per family (alpha = {s['alpha_per_family_week']:.3f}). "
                   "Thresholds come from 2024 variability; 2025 shows how the monitor behaves.")  # fmt: skip
        st.dataframe(rates.style.format("{:.1%}"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Concept drift: CUSUM on daily skill")
        cd = pd.DataFrame(m["concept_daily"])
        if not cd.empty:
            cd["day"] = pd.to_datetime(cd["day"])
            h = s["concept_drift"]["log_skill"]["h"]
            fig = go.Figure(go.Scatter(x=cd["day"], y=cd["log_skill_cusum"], mode="lines",
                                       line=dict(color=SERIES[0], width=2), name="CUSUM statistic"))  # fmt: skip
            alarms = cd[cd["log_skill_alarm"].astype(bool)]
            fig.add_trace(go.Scatter(x=alarms["day"], y=alarms["log_skill_cusum"], mode="markers",
                                     marker=dict(color=SERIES[7], size=9), name="Alarm"))  # fmt: skip
            fig.add_hline(
                y=h,
                line_dash="dash",
                line_color=TEXT2,
                annotation_text=f"decision limit h = {h:.2f}",
            )
            fig.update_layout(height=320, yaxis_title="Two-sided CUSUM", xaxis_title="Day",
                              legend=dict(orientation="h", y=-0.25))  # fmt: skip
            st.plotly_chart(fig, width="stretch")
            table_view(cd, "Daily CUSUM")
            arl = s["concept_drift"]["log_skill"]["estimated_arl_days"]
            st.caption(f"Skill = MAE of the model / MAE of the seasonal naive. h gives an in-control run length of "
                       f"{arl:.0f} days on a block bootstrap of 2024.")  # fmt: skip
    with c2:
        st.subheader("80% interval coverage")
        cov = pd.DataFrame(m["coverage"])
        if not cov.empty:
            cov["window"] = pd.to_datetime(cov["window"])
            lo, hi = s["coverage"]["band"]
            fig = go.Figure(go.Scatter(x=cov["window"], y=cov["coverage"], mode="lines+markers",
                                       line=dict(color=SERIES[0], width=2), marker=dict(size=8), name="Observed"))  # fmt: skip
            fig.add_hrect(y0=lo, y1=hi, fillcolor="rgba(0,0,0,0.05)", line_width=0)
            fig.add_hline(y=0.8, line_dash="dash", line_color=TEXT2, annotation_text="nominal 80%")
            fig.update_layout(
                height=320,
                yaxis_tickformat=".0%",
                yaxis_title="Coverage",
                xaxis_title="Week starting",
            )
            st.plotly_chart(fig, width="stretch")
            table_view(cov, "Weekly coverage")
            st.caption(f"Shaded: calibrated band {lo:.1%}-{hi:.1%} (2024 week-to-week variation). "
                       f"Method monitored: {s['coverage']['method_monitored']}.")  # fmt: skip

    st.subheader("Which drift statistic? Validation with injected problems")
    methods = pd.DataFrame(m["methods"])
    if not methods.empty:
        st.dataframe(methods, hide_index=True, width="stretch")
        st.caption(f"Primary feature-drift statistic chosen by the pre-registered rule: **{s['primary_drift_statistic']}**. "
                   "Every method is compared at its own calibrated threshold (the same false-alert budget).")  # fmt: skip

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Slices flagged (BH, q = 0.10)")
        sl = pd.DataFrame(m["slices"])
        if sl.empty:
            st.info("No slice flagged.")
        else:
            st.dataframe(
                sl[["week", "slice", "log_skill", "p", "silent"]],
                hide_index=True,
                width="stretch",
                height=320,
            )
            st.caption("Silent = the slice degraded in a week when no aggregate family alerted.")
    with c2:
        st.subheader("Residual anomalies (zone-days, BH q = 0.05)")
        an = pd.DataFrame(m["anomalies"])
        if not an.empty:
            an["week"] = pd.to_datetime(an["week"])
            fig = go.Figure(go.Bar(x=an["week"], y=an["flagged"], marker_color=SERIES[1]))
            fig.update_layout(
                height=320, yaxis_title="Flagged zone-days", xaxis_title="Week starting"
            )
            st.plotly_chart(fig, width="stretch")
            table_view(an, "Anomalies by week")

    st.subheader("Data quality")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Schema (bronze months)**")
        sch = pd.DataFrame(m["schema_months"])
        if not sch.empty:
            changed = sch[(sch["added"].fillna("") != "") | (sch["removed"].fillna("") != "") |
                          (sch["retyped"].fillna("") != "") | ~sch["gate_pass"]]  # fmt: skip
            st.metric(
                "Months failing the contract",
                int((~sch["gate_pass"]).sum()),
                help="Required column missing or incompatible type",
            )
            st.dataframe(
                changed[["month", "added", "removed", "retyped", "gate_pass"]],
                hide_index=True,
                width="stretch",
            )
    with c2:
        st.markdown("**Training-serving skew**")
        sk = pd.DataFrame(m["skew"])
        if not sk.empty:
            st.metric(
                "Mismatching feature values",
                int(sk["mismatches"].sum()),
                help="Independent online recomputation vs the training frame",
            )
            st.dataframe(sk, hide_index=True, width="stretch")
    with c3:
        st.markdown("**Completeness and validity**")
        comp = pd.DataFrame(m["completeness"])
        val = pd.DataFrame(m["validity"])
        if not comp.empty:
            st.metric("Completeness alerts (weeks)", int(comp["alert"].sum()))
        if not val.empty:
            st.metric("Validity alerts (months)", int(val["alert"].sum()))

    st.subheader("Quality gates, retraining and model registry")
    gates = pd.DataFrame(m["gates"])
    if gates.empty:
        st.info("Gates not evaluated yet (`phase6 --stage gates`).")
    else:
        st.dataframe(gates, hide_index=True, width="stretch")
    life = m["lifecycle"]
    if life:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Retraining recommendations: 2025 backtest**")
            st.dataframe(pd.DataFrame(life["retrain_backtest"])[["policy", "vs", "ratio", "ci_low", "ci_high"]],
                         hide_index=True, width="stretch")  # fmt: skip
            st.caption(f"Refits: triggered {life['refits']['triggered']}, monthly {life['refits']['monthly']}. "
                       "Ratio < 1: fewer absolute errors than the reference.")  # fmt: skip
        with c2:
            st.markdown("**Champion-challenger and rollback**")
            runs = pd.DataFrame([{k: r[k] for k in ("label", "promoted_at", "rolled_back_at", "rollback_delay_days")}
                                 for r in life["champion_challenger"]])  # fmt: skip
            st.dataframe(runs, hide_index=True, width="stretch")
            st.caption("`drill`: promotion forced at week 4 and the challenger degraded x1.3 two weeks later; "
                       "`drill_control`: the same promotion without the degradation (counts false rollbacks).")  # fmt: skip
        ev = pd.DataFrame(m["registry_events"])
        if not ev.empty:
            st.dataframe(ev, hide_index=True, width="stretch", height=260)
