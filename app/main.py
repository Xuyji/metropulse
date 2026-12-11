"""MetroPulse decision intelligence app. Run: `uv run streamlit run app/main.py`."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="MetroPulse", page_icon=":material/insights:", layout="wide")

pages = [
    st.Page(
        "views/overview.py", title="Executive Overview", icon=":material/dashboard:", default=True
    ),
    st.Page("views/geospatial.py", title="Geospatial Intelligence", icon=":material/map:"),
    st.Page("views/forecasting.py", title="Forecasting Lab", icon=":material/query_stats:"),
    st.Page("views/optimizer.py", title="Decision Optimizer", icon=":material/tune:"),
    st.Page("views/policy.py", title="Policy Analysis", icon=":material/policy:"),
    st.Page("views/observability.py", title="ML Observability", icon=":material/monitor_heart:"),
    st.Page("views/methodology.py", title="Research & Methodology", icon=":material/menu_book:"),
    st.Page(
        "views/reproducibility.py",
        title="Reproducibility & Limitations",
        icon=":material/verified:",
    ),
]
nav = st.navigation(pages)

with st.sidebar:
    from metropulse.ui.theme import api, get

    st.caption("MetroPulse · NYC HVFHV decision science")
    try:
        h = get("/health")
        st.caption(f"Data profile `{h['profile']}` · API `{api().mode}`")  # code span: not a link
        if h["status"] != "ok":
            missing = [k for k, v in h["artifacts"].items() if not v]
            st.caption(f"Degraded: missing {', '.join(missing)}")
        if h["serving_generated_at"]:
            st.caption(f"Artifacts built {h['serving_generated_at'][:16].replace('T', ' ')} UTC")
    except Exception as e:  # health must never take the app down
        st.caption(f"API health unavailable: {e}")
    st.caption("Historical replay of public data. Not a live feed; not production.")

nav.run()
