"""Phase 1, 2, 4 and 5 sections for the Forecasting Lab and the Decision Optimizer (ADR-0020).
Every number is read from a phase artifact through the API; a phase not run yet shows what is
missing and the command that builds it."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from metropulse.ui.client import ApiError
from metropulse.ui.theme import SERIES, TEXT2, badge, get, load, table_view


def phase_info(phase: str) -> dict[str, Any] | None:
    p = load(lambda: get("/phases"), "phase results")
    if not p:
        return None
    info: dict[str, Any] = p[phase]
    if not info["available"]:
        st.info(f"Not built yet. Build it with `{info['command']}`.")
        return None
    return info


def table(name: str) -> pd.DataFrame | None:
    try:
        t = get(f"/metrics/tables/{name}")
    except ApiError as e:
        if e.status == 503:
            st.info(f"Not built yet: {e.detail}")
        else:
            st.error(f"Could not load {name} ({e.status}): {e.detail}")
        return None
    return pd.DataFrame(t["rows"])


def _ratio_chart(df: pd.DataFrame, label_col: str, title: str) -> None:
    """Ratio vs a reference with its family-wise interval; < 1 means better than the reference."""
    d = df.sort_values("ratio")
    fig = go.Figure(go.Scatter(
        x=d["ratio"], y=d[label_col], mode="markers", marker=dict(color=SERIES[0], size=9),
        error_x=dict(type="data", symmetric=False, array=d["fw_ci_high"] - d["ratio"],
                     arrayminus=d["ratio"] - d["fw_ci_low"], color=SERIES[0]),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))  # fmt: skip
    fig.add_vline(x=1.0, line_dash="dash", line_color=TEXT2)
    fig.update_layout(height=60 + 34 * len(d), xaxis_title=title, yaxis_title="", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")


def phase1_section() -> None:
    st.header("Model selection (Phase 1)")
    info = phase_info("phase1")
    if not info:
        return
    badge("evaluation", info["sources"])
    sel = info["summaries"].get("select_summary", {})
    st.markdown(f"**Adopted model: `{sel.get('winner', 'n/a')}`.** Rule: {sel.get('rule', '')}")
    drift = info["summaries"].get("drift_summary")
    if drift:
        st.markdown(
            f"**Retraining cadence: {drift.get('adopted_cadence')}.** {drift.get('rule', '')}"
        )
    c = table("phase1_comparisons")
    if c is not None and not c.empty:
        part = c[c["slice"] == "all zones"]
        st.caption("Mean absolute error vs the incumbent LightGBM on four 2025 selection folds, "
                   "with simultaneous (family-wise) 95% intervals. Below 1 = better.")  # fmt: skip
        _ratio_chart(part, "candidate", "MAE ratio vs incumbent")
        table_view(c, "All candidates and slices")
    costs = table("phase1_costs")
    if costs is not None:
        table_view(costs, "Fit time, latency and model size per candidate")


def phase2_section() -> None:
    st.header("External data (Phase 2)")
    info = phase_info("phase2")
    if not info:
        return
    badge("evaluation", info["sources"])
    s = info["summaries"]["phase2_summary"]
    adopted = s.get("adopted") or []
    st.markdown(
        f"**Adopted groups: {', '.join(adopted) if adopted else 'none'}.** Rule: {s.get('rule', '')}"
    )
    for k, v in (s.get("unavailable") or {}).items():
        st.markdown(f"- Not used, **{k}**: {v}")
    c = table("phase2_comparisons")
    if c is not None and not c.empty:
        _ratio_chart(c[c["slice"] == "all zones"], "candidate", "MAE ratio vs no external data")
        table_view(c, "Every group and slice")


def phase4_section() -> None:
    st.header("Prediction intervals (Phase 4)")
    info = phase_info("phase4")
    if not info:
        return
    badge("evaluation", info["sources"])
    s = info["summaries"].get("phase4_summary", {})
    st.markdown(f"**Adopted interval method: `{s.get('winner', 'n/a')}`.** {s.get('rule', '')}")
    o = table("phase4_overall")
    if o is not None and not o.empty:
        cols = [c for c in ("method", "cov_50", "cov_80", "cov_95", "width_80", "wis", "calibration_error",
                            "zones_outside_75_85") if c in o.columns]  # fmt: skip
        d = o.sort_values("wis")
        fig = go.Figure(
            go.Bar(x=d["method"], y=d["cov_80"], marker_color=SERIES[0], name="80% coverage")
        )
        fig.add_hline(y=0.8, line_dash="dash", line_color=TEXT2, annotation_text="nominal 80%")
        fig.update_layout(
            height=300, yaxis_tickformat=".0%", yaxis_title="Observed 80% coverage, 2025"
        )
        st.plotly_chart(fig, width="stretch")
        table_view(d[cols], "Coverage, width and interval score per method")
    an = info["summaries"].get("anomaly_summary")
    if an:
        st.markdown(f"**Anomaly flags (p < {an['flag_p']}):** {an['ordinary_flag_rate']:.2%} of ordinary hours "
                    f"(nominal {an['nominal_false_alarm_rate']:.0%}); a non-probabilistic baseline flags "
                    f"{an['ordinary_mad_flag_rate']:.2%}.")  # fmt: skip
        inj = table("phase4_anomaly_injection")
        if inj is not None:
            badge("simulated")
            table_view(inj, "Recall on injected (SIMULATED) anomalies")


def phase5_section() -> None:
    st.header("Forecast-driven allocation across 2025 (Phase 5)")
    info = phase_info("phase5")
    if not info:
        return
    badge("simulated", info["sources"])
    s = info["summaries"]["phase5_summary"]
    st.caption(s.get("note", ""))
    d = s.get("decision", {})
    st.markdown(
        f"**Adopted policy for the holdout extension: `{d.get('adopted_policy', 'n/a')}`** ({d.get('reason', '')})."
    )
    lad = table("phase5_ladder")
    if lad is not None and not lad.empty:
        fig = go.Figure(go.Scatter(x=lad["forecast_mae"], y=lad["total_cost"], mode="markers+text",
                                   text=lad["label"], textposition="top center",
                                   marker=dict(color=SERIES[0], size=11)))  # fmt: skip
        fig.update_layout(
            height=320, xaxis_title="First-hour forecast MAE", yaxis_title="Simulated cost per day"
        )
        st.subheader("Does a better forecast give a better allocation?")
        st.plotly_chart(fig, width="stretch")
        table_view(lad, "Forecast accuracy vs simulated cost")
    hyp = table("phase5_hypotheses")
    if hyp is not None:
        st.subheader("Pre-registered comparisons (paired, cluster bootstrap, Holm)")
        st.dataframe(hyp, hide_index=True, width="stretch")
    pareto = table("phase5_pareto")
    if pareto is not None and not pareto.empty:
        st.subheader("Trade-off frontiers")
        w = pareto[pareto["frontier"] == "plan_cost"]
        fig = go.Figure()
        for i, (pol, part) in enumerate(w.groupby("policy")):
            part = part.sort_values("value")
            fig.add_trace(go.Scatter(x=part["repositioning_cost"], y=part["unmet_rate"], mode="lines+markers",
                                     name=pol, line=dict(color=SERIES[i % len(SERIES)], width=2)))  # fmt: skip
        fig.update_layout(height=340, xaxis_title="Repositioning cost per day", yaxis_title="Unmet demand",
                          yaxis_tickformat=".1%")  # fmt: skip
        st.plotly_chart(fig, width="stretch")
        table_view(pareto, "Every frontier point")
