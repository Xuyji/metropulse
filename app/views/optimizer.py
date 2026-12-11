"""Decision Optimizer: run the SIMULATED fleet model and compare policies."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from metropulse.ui.client import ApiError
from metropulse.ui.maps import choropleth, quantile_bins
from metropulse.ui.phases_view import phase5_section
from metropulse.ui.theme import (
    POLICY_LABELS,
    SERIES,
    api,
    badge,
    get,
    load,
    page,
    simulated_banner,
    table_view,
)

page("Decision Optimizer", "Turn forecasts into fleet positioning decisions inside a hypothetical simulator, "
     "and see what each policy trades off.")  # fmt: skip
simulated_banner()

tab_run, tab_sens, tab_year = st.tabs(
    ["Run a scenario", "Sensitivity (precomputed)", "Forecast-driven policies, 2025"]
)

with tab_run:
    st.header("Run a scenario")
    bounds = load(lambda: get("/optimization/bounds"), "simulation window")
    if bounds:
        with st.form("scenario"):
            c1, c2, c3 = st.columns(3)
            b = bounds
            day = c1.date_input("Simulated day", value=date.fromisoformat(str(b["default_day"])),
                                min_value=date.fromisoformat(str(b["first_day"])),
                                max_value=date.fromisoformat(str(b["last_day"])),
                                help="Historical demand of this day is replayed")  # fmt: skip
            fleet = c2.slider(
                "Fleet size (x vehicles needed for the mean hour)", 0.5, 2.0, 1.0, 0.05
            )
            shock = c3.slider("Demand shock (realized / historical)", 0.7, 1.5, 1.0, 0.05,
                              help="Applied to realized demand only; forecasts do not see it")  # fmt: skip
            c4, c5, c6 = st.columns(3)
            cost = c4.slider(
                "Repositioning cost per vehicle-minute (abstract units)", 0.0, 3.0, 0.5, 0.1
            )
            rho = c5.slider("Minimum service for low-volume zones", 0.0, 1.0, 0.5, 0.05,
                            help="Capacity >= this share of forecast demand in zones under 10 trips/h")  # fmt: skip
            hour = c6.number_input("Hour to map", 0, 23, 18)
            policies = st.multiselect("Policies", list(POLICY_LABELS), default=["static_historical", "proportional",
                                      "point_forecast_opt"], format_func=lambda p: POLICY_LABELS[p])  # fmt: skip
            st.caption(
                "Measured on the development desktop (docs/benchmarks.md, fleet run.json): the scenario LP takes "
                "about 10-18 s per "
                "simulated day, the other policies about 1.5 s each; the first run also loads the data."
            )
            submitted = st.form_submit_button("Run simulation", type="primary")

        if submitted:
            if not policies:
                st.warning("Choose at least one policy.")
            else:
                body = {"day": str(day), "fleet_multiplier": fleet, "demand_shock": shock,
                        "reposition_cost_per_minute": cost, "min_service_ratio": rho, "policies": policies,
                        "hour_of_day": int(hour)}  # fmt: skip
                try:
                    with st.spinner("Solving hourly LPs and simulating the day..."):
                        st.session_state["scenario_result"] = api().post(
                            "/optimization/scenarios", body
                        )
                except ApiError as e:
                    st.error(f"Simulation failed ({e.status}): {e.detail}")

        res = st.session_state.get("scenario_result")
        if res:
            badge("simulated", res["sources"])
            rq = res["request"]
            st.caption(f"Day {rq['day']} · fleet {res['fleet_size']:,.0f} vehicles · demand {res['demand_trips']:,.0f} "
                       f"trips · solved in {res['runtime_seconds']:.1f} s")  # fmt: skip
            rows = []
            for r in res["results"]:
                m = r["metrics"]
                rows.append({"Policy": POLICY_LABELS[r["policy"]], "Unmet demand": m["unmet_rate"],
                             "Utilization": m["utilization"], "Repositioning cost": m["repositioning_cost"],
                             "Vehicles repositioned": m["repositioned_vehicles"],
                             "Low-volume zone service": m.get("low_volume_service_rate"),
                             "Borough disparity": m.get("borough_disparity"),
                             "Min-service violations": m["min_service_violations"], "Solver s": m["solver_seconds"]})  # fmt: skip
            tab = pd.DataFrame(rows)
            st.dataframe(tab.style.format({"Unmet demand": "{:.1%}", "Utilization": "{:.1%}", "Repositioning cost": "{:,.0f}",
                                           "Vehicles repositioned": "{:,.0f}", "Low-volume zone service": "{:.1%}",
                                           "Borough disparity": "{:.3f}", "Min-service violations": "{:.0f}",
                                           "Solver s": "{:.1f}"}, na_rep="n/a"), hide_index=True, width="stretch")  # fmt: skip
            fig = px.scatter(tab, x="Repositioning cost", y="Unmet demand", text="Policy")
            fig.update_traces(
                marker=dict(size=12, color=SERIES[0]), textposition="top center", cliponaxis=False
            )
            fig.update_layout(
                margin=dict(l=60, r=120, t=40, b=40),
                height=340,
                yaxis_tickformat=".1%",
                title="Cost and service tradeoff (this simulated day)",
            )
            st.plotly_chart(fig, width="stretch")
            table_view(tab, "Policies in this scenario")

            geo = load(lambda: get("/zones/geojson"), "zone geometry")
            if geo and len(res["results"]) >= 1:
                st.subheader(f"Vehicle allocation at {int(rq['hour_of_day']):02d}:00")
                names = [r["policy"] for r in res["results"]]
                c1, c2 = st.columns(2)
                a = c1.selectbox("Left map", names, index=0, format_func=lambda p: POLICY_LABELS[p])
                b = c2.selectbox(
                    "Right map", names, index=len(names) - 1, format_func=lambda p: POLICY_LABELS[p]
                )
                by = {r["policy"]: r for r in res["results"]}
                maps = {
                    pol: {int(k): float(v) for k, v in by[pol]["staged_vehicles"].items()}
                    for pol in (a, b)
                }
                shared = quantile_bins(
                    [v for m in maps.values() for v in m.values()]
                )  # one scale for both
                for col, pol in ((c1, a), (c2, b)):
                    with col:
                        choropleth(
                            geo,
                            maps[pol],
                            "Vehicles staged",
                            fmt="{:,.0f}",
                            height=400,
                            edges=shared,
                        )


with tab_sens:
    st.header("Sensitivity analysis (precomputed)")
    sens = load(lambda: get("/metrics/tables/fleet_intervals"), "precomputed sensitivity runs")
    if sens:
        badge("simulated", sens["sources"])
        df = pd.DataFrame(sens["rows"])
        base = df[(df["experiment"] == "base")]
        n_days = int(base["days"].max()) if "days" in base.columns else None
        st.subheader(f"Base case: {n_days} simulated days, 95% intervals over days" if n_days
                     else "Base case, 95% intervals over days")  # fmt: skip
        show = base[
            base["metric"].isin(
                ["unmet_rate", "repositioning_cost", "low_volume_service_rate", "utilization"]
            )
        ]
        piv = show.assign(cell=show.apply(lambda r: f"{r['mean']:.4g} [{r['ci_low']:.4g}, {r['ci_high']:.4g}]", axis=1)
                          ).pivot(index="policy", columns="metric", values="cell")  # fmt: skip
        piv.index = [POLICY_LABELS.get(p, p) for p in piv.index]
        st.dataframe(piv, width="stretch")
        factor = st.selectbox("Factor", ["fleet_mult", "cost", "rho", "shock"], format_func=lambda f: {
            "fleet_mult": "Fleet size", "cost": "Repositioning cost", "rho": "Minimum service", "shock": "Demand shock"}[f])  # fmt: skip
        metric = st.selectbox(
            "Metric", ["unmet_rate", "repositioning_cost", "low_volume_service_rate"]
        )
        part = df[
            (df["experiment"].str.startswith(f"{factor}="))
            | (df["experiment"] == "base_sensitivity_days")
        ]
        part = part[part["metric"] == metric].copy()
        defaults = {"fleet_mult": 1.0, "cost": 0.5, "rho": 0.5, "shock": 1.0}
        part["value"] = part["experiment"].map(
            lambda e: defaults[factor] if e == "base_sensitivity_days" else float(e.split("=")[1])
        )
        part["Policy"] = part["policy"].map(POLICY_LABELS)
        fig = px.line(part.sort_values("value"), x="value", y="mean", color="Policy", markers=True,
                      category_orders={"Policy": list(POLICY_LABELS.values())})  # fmt: skip
        fig.update_layout(height=380, xaxis_title=factor, yaxis_title=metric,
                          yaxis_tickformat=".1%" if "rate" in metric else ",.0f")  # fmt: skip
        st.plotly_chart(fig, width="stretch")
        table_view(part, "Sensitivity values")
        st.caption("One factor at a time around the base case, 7 simulated days each. The oracle sees realized "
                   "demand: a hindsight benchmark for the simulation objective, not a policy.")  # fmt: skip


with tab_year:
    phase5_section()
