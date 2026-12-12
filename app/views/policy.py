"""Policy Analysis: the 2025 Manhattan congestion pricing study (Phase 3, ADR-0015).

The page states the label the pre-registered rule gives the estimate ("causal estimate" or
"difference-in-differences association") before any number, and shows each condition."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from metropulse.policy_analysis import CHECK_REPS, HEADLINE_REPS
from metropulse.ui.phases_view import phase_info, table
from metropulse.ui.theme import SERIES, TEXT2, badge, page, table_view

page("Policy Analysis", "Did the January 2025 congestion charge change ride-hail trips into Manhattan's "
     "toll zone? Observational data, pre-registered methods (ADR-0015).")  # fmt: skip


def pct(c: float) -> float:
    """Log-point coefficient to percent change."""
    return (math.exp(c) - 1) * 100


def p_text(p: float | None, reps: int) -> str:
    """A bootstrap p-value with B draws cannot go below 1/(B+1): show that floor as a bound."""
    if p is None or math.isnan(p):
        return "n/a"
    floor = 1 / (reps + 1)
    return f"≤ {floor:.4g}" if p <= floor * (1 + 1e-9) else f"{p:.4f}"


def p_relation(p: float | None, reps: int) -> str:
    """p_text for prose: '≤ 0.0001' or '= 0.0360'."""
    t = p_text(p, reps)
    return t if t.startswith("≤") or t == "n/a" else f"= {t}"


info = phase_info("phase3")
if info:
    res = info["summaries"]["phase3_results"]
    badge("evaluation", info["sources"])
    lang = res.get("language", {})
    label = lang.get("label", "not assessed")
    st.header(f"Headline: {label}")
    st.caption("The label comes from ADR-0015's rule, applied mechanically: it says 'causal estimate' only if "
               "every condition below holds.")  # fmt: skip
    rows = [{"Condition": k.replace("_", " "), "Holds": "yes" if v else "no"}
            for k, v in lang.get("conditions", {}).items()]  # fmt: skip
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    p = res.get("primary", {})
    if p:
        c1, c2, c3 = st.columns(3)
        c1.metric("Change in daily trips, toll-zone pickups", f"{pct(p['coef']):+.1f}%",
                  help="exp(coefficient) - 1, two-way fixed-effects difference-in-differences")  # fmt: skip
        c2.metric("95% interval", f"{pct(p['ci_low']):+.1f}% to {pct(p['ci_high']):+.1f}%")
        c3.metric(
            "Wild cluster bootstrap p",
            p_text(p.get("wild_p"), HEADLINE_REPS),
            help=f"{HEADLINE_REPS:,} draws: the smallest p-value they can show is 1/{HEADLINE_REPS + 1:,}",
        )
        sample = res.get("sample", {})
        if sample:
            st.caption(", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sample.items()))

    st.header("Methods side by side")
    methods = []
    for name, key in (("Difference-in-differences (primary)", "primary"),
                      ("Two-way clustered errors", "primary_two_way"), ("Doubly robust DiD", "dr_did")):  # fmt: skip
        r = res.get(key) or {}
        est = r.get("coef", r.get("att"))  # the doubly robust estimator reports an ATT (log trips)
        if est is not None:
            methods.append({"Method": name, "Estimate %": round(pct(est), 2),
                            "Low %": round(pct(r.get("ci_low", float("nan"))), 2),
                            "High %": round(pct(r.get("ci_high", float("nan"))), 2),
                            "Note": "" if r.get("supported", True) else "weak overlap: read with care"})  # fmt: skip
    sc, its = res.get("synthetic_control", {}), res.get("its", {})
    if sc:
        st.markdown(f"**Synthetic control:** post-period gap {sc.get('post_mean_gap_pct', float('nan')):+.1f}% "
                    f"(placebo p = {sc.get('p_value', float('nan')):.3f}, {sc.get('donors', '?')} donor zones).")  # fmt: skip
    if "coef" in its:
        st.markdown(f"**Interrupted time series, toll zone only (descriptive):** level change "
                    f"{pct(its['coef']):+.1f}% ({pct(its['ci_low']):+.1f}% to {pct(its['ci_high']):+.1f}%).")  # fmt: skip
    if methods:
        st.dataframe(pd.DataFrame(methods), hide_index=True, width="stretch")
    pt = res.get("parallel_trends", {})
    if pt:
        st.markdown(f"**Parallel trends (pre-period event-study coefficients jointly zero):** wild bootstrap "
                    f"p {p_relation(pt.get('wild_bootstrap_p'), HEADLINE_REPS)}. Breakdown M = "
                    f"{res.get('breakdown_m', float('nan')):.2f}: the effect stays non-zero unless the post-period "
                    "trend violation exceeds M times the largest pre-period deviation.")  # fmt: skip

    ev = table("phase3_event_study")
    if ev is not None and {"coef", "ci_low", "ci_high"} <= set(ev.columns):
        st.subheader("Event study (year-over-year)")
        x = ev.iloc[:, 0].astype(str)
        fig = go.Figure(go.Scatter(x=x, y=ev["coef"], mode="markers", marker=dict(color=SERIES[0], size=8),
                                   error_y=dict(type="data", symmetric=False, array=ev["ci_high"] - ev["coef"],
                                                arrayminus=ev["coef"] - ev["ci_low"], color=SERIES[0])))  # fmt: skip
        fig.add_hline(y=0, line_dash="dash", line_color=TEXT2)
        fig.update_layout(height=340, yaxis_title="Coefficient (log trips)", xaxis_title="")
        st.plotly_chart(fig, width="stretch")
        table_view(ev, "Event-study coefficients")

    st.header("Assumption checks, placebos and robustness")
    checks = []
    for name, r in res.get("checks", {}).items():
        if "error" in r:
            checks.append({"Check": name.replace("_", " "), "Estimate %": None, "Low %": None, "High %": None,
                           "p": None, "Note": r["error"]})  # fmt: skip
        elif "coef" in r:
            p_cell = (
                p_text(r["wild_p"], CHECK_REPS)
                if "wild_p" in r
                else f"{r.get('p', float('nan')):.2g} (analytic)"
            )
            # outcome in trips, not logs: scale to the toll zone's pre-period mean
            if "pct_of_treated_pre_mean" in r:
                k = r["pct_of_treated_pre_mean"] / r["coef"]
                est, lo, hi = r["pct_of_treated_pre_mean"], r["ci_low"] * k, r["ci_high"] * k
                note = f"{r['coef']:+.0f} trips/day, as % of the toll-zone pre-period mean"
            else:
                est, lo, hi, note = pct(r["coef"]), pct(r["ci_low"]), pct(r["ci_high"]), ""
            checks.append({"Check": name.replace("_", " "), "Estimate %": round(est, 2), "Low %": round(lo, 2),
                           "High %": round(hi, 2), "p": p_cell, "Note": note})  # fmt: skip
    if checks:
        st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
        st.caption(f"p: wild cluster bootstrap with {CHECK_REPS:,} draws, so '≤ {1 / (CHECK_REPS + 1):.4g}' is the "
                   "smallest value it can show; 'analytic' marks a check without a bootstrap.")  # fmt: skip

    sec = res.get("secondary", {})
    if sec:
        st.header("Secondary outcomes")
        st.dataframe(pd.DataFrame([{"Outcome": k.replace("_", " "), "Change %": round(v.get("pct", float("nan")), 2),
                                    "p": p_text(v.get("wild_p"), HEADLINE_REPS)} for k, v in sec.items()]),
                     hide_index=True, width="stretch")  # fmt: skip

    st.header("Descriptive context (not causal)")
    badge("historical")
    for name, title in (("phase3_yoy_by_flow", "Year-over-year change by trip type"),
                        ("phase3_charge_by_class", "Share of trips paying the charge, 2025"),
                        ("phase3_speeds", "MTA traffic speeds in and around the zone")):  # fmt: skip
        t = table(name)
        if t is not None:
            st.subheader(title)
            st.dataframe(t, hide_index=True, width="stretch")
    st.caption("Return-to-office, seasonality and other 2025 changes are confounders the design tries to remove; "
               "docs/policy/ holds the full report and its limitations.")  # fmt: skip
