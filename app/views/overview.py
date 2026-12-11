"""Executive Overview: volume, geography, forecast accuracy, operational risk."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from metropulse.ui.maps import choropleth
from metropulse.ui.theme import (
    MODEL_LABELS,
    SERIES,
    badge,
    fmt_int,
    fmt_pct,
    get,
    load,
    page,
    table_view,
    years_available,
)

page("Executive Overview", "NYC high-volume for-hire trips 2023-2025: what happened, how well it can be "
     "forecast, and where the forecasts are fragile.")  # fmt: skip

monthly = load(lambda: get("/volume/monthly"), "monthly volume")
final_h = load(lambda: get("/metrics/tables/final_horizon"), "forecast accuracy")
intervals = load(lambda: get("/metrics/intervals"), "interval calibration")
health = load(lambda: get("/model-health"), "model health")

c1, c2, c3, c4 = st.columns(4)
if monthly:
    mv = pd.DataFrame(monthly["rows"])
    c1.metric("Trips in the panel, 2023-25", fmt_int(mv["trips"].sum()),
              help="Historical: accepted completed trips 2023-2025, excluding the DST-overlap hours "
                   "(which are not modelled). The site counts all accepted trips.")  # fmt: skip
if final_h:
    fh = pd.DataFrame(final_h["rows"])
    best = fh[(fh["model"] == "lgb_tuned") & (fh["horizon"] == 1)]["wape"].iloc[0]
    base = fh[(fh["model"] == "seasonal_naive") & (fh["horizon"] == 1)]["wape"].iloc[0]
    c2.metric("WAPE 1 h, 2025", fmt_pct(best), delta=f"{100 * (best - base):+.1f} pts vs naive",
              delta_color="inverse", help="Evaluation: zone-hour WAPE of tuned LightGBM, 1 hour ahead, on the untouched 2025 test year")  # fmt: skip
if intervals:
    c3.metric("Band coverage", fmt_pct(intervals["observed_coverage_final"]),
              help="Evaluation: share of 2025 actuals inside the nominal 80% prediction band")  # fmt: skip
if health:
    c4.metric("Retrain triggers", str(len(health["retrain_triggers"])),
              help="Evaluation: retraining triggers fired in the monitoring replay (same alert 2 weeks running)")  # fmt: skip

st.header("Historical trip volume")
if monthly:
    badge("historical", monthly["sources"])
    mv = pd.DataFrame(monthly["rows"])
    main = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    mv["borough"] = mv["borough"].where(mv["borough"].isin(main), "Other (EWR, unknown)")
    agg = mv.groupby(["month", "borough"], as_index=False)["trips"].sum()
    fig = px.area(agg, x="month", y="trips", color="borough", category_orders={"borough": [*main, "Other (EWR, unknown)"]},
                  labels={"trips": "Completed trips per month", "month": ""})  # fmt: skip
    fig.update_traces(line=dict(width=0.5))
    fig.update_layout(height=340, legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    table_view(agg, "Monthly trips by borough")

left, right = st.columns([1.15, 1])
with left:
    st.header("Geographic service pattern")
    years = years_available()
    year = (
        (st.segmented_control("Year", years, default=years[-1], key="ov_year") or years[-1])
        if years
        else None
    )
    stats = load(lambda: get("/zones/stats", year=year), "zone statistics") if year else None
    geo = load(lambda: get("/zones/geojson"), "zone geometry")
    if stats and geo:
        badge("historical", stats["sources"])
        choropleth(geo, {s["zone_id"]: s["mean_trips_per_hour"] for s in stats["stats"]},
                   "Mean completed trips per hour", height=430)  # fmt: skip
with right:
    st.header("Forecast accuracy, 2025 test year")
    if final_h:
        badge("evaluation", final_h["sources"])
        fh = pd.DataFrame(final_h["rows"])
        order = [
            "seasonal_naive",
            "hist_median_4wk",
            "poisson_glm",
            "negbin_glm",
            "lgb_default",
            "lgb_tuned",
        ]
        fh = fh[fh["model"].isin(order)].assign(model_label=lambda d: d["model"].map(MODEL_LABELS),
                                                h=lambda d: d["horizon"].astype(str) + " h")  # fmt: skip
        fig = px.bar(fh, y="model_label", x="wape", color="h", barmode="group", orientation="h",
                     category_orders={"model_label": [MODEL_LABELS[m] for m in order], "h": ["1 h", "6 h", "24 h"]},
                     color_discrete_sequence=SERIES,
                     labels={"wape": "WAPE (lower is better)", "model_label": "", "h": "Horizon"})  # fmt: skip
        fig.update_layout(height=430, xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        table_view(fh, "Accuracy by model and horizon")

st.header("Operational risk indicators")
r1, r2 = st.columns(2)
with r1:
    stress = load(lambda: get("/metrics/tables/final_stress"), "stress-period accuracy")
    if stress:
        badge("evaluation", stress["sources"])
        s = pd.DataFrame(stress["rows"])
        s = s[s["model"].isin(["seasonal_naive", "lgb_tuned"])].pivot(
            index="stress", columns="model", values="wape"
        )
        s.columns = [MODEL_LABELS[c] for c in s.columns]
        s.index = [str(i).replace("_", " ").capitalize() for i in s.index]
        st.caption(
            "WAPE in unusual periods vs normal days (2025). Holidays are where forecasts degrade most."
        )
        st.dataframe(s.style.format("{:.1%}"), width="stretch")
with r2:
    if health:
        badge("evaluation", health["sources"])
        st.caption(
            "Monitoring alerts from the reliability replay (pilot window). Thresholds: docs/monitoring.md."
        )
        alerts = pd.DataFrame(health["alerts"])
        if not alerts.empty:
            summary = alerts.groupby(["kind", "severity"]).size().rename("weeks").reset_index()
            st.dataframe(summary, width="stretch", hide_index=True)
        else:
            st.info("No monitoring alerts in the replayed window.")
        trig = pd.DataFrame(health["retrain_triggers"])
        if not trig.empty:
            st.caption("Retraining triggers (same alert in 2 consecutive weeks)")
            st.dataframe(trig, width="stretch", hide_index=True)
        else:
            st.info("No retraining trigger fired.")
