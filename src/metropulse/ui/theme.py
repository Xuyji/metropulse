"""Visual system for the app: typography, colours, provenance badges, chart template, data access.

Colours follow the dataviz reference palette (fixed categorical order, one sequential blue ramp).
Text never carries meaning through colour alone: every badge also says what it is.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from html import escape
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from metropulse.ui.client import Api, ApiError

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#5c5c5c", "#e6e6e6", "#ffffff"
MODEL_LABELS = {"seasonal_naive": "Seasonal naive", "hist_median_4wk": "4-week median",
                "poisson_glm": "Poisson GLM", "negbin_glm": "Neg. binomial GLM",
                "lgb_default": "LightGBM default", "lgb_tuned": "LightGBM tuned",
                "lgb_tuned_refit": "LightGBM tuned, quarterly refit",
                "negbin_glm_refit": "Neg. binomial GLM, quarterly refit"}  # fmt: skip
POLICY_LABELS = {"static_historical": "Static historical", "proportional": "Proportional to forecast",
                 "point_forecast_opt": "Point-forecast LP", "uncertainty_aware_opt": "Scenario LP",
                 "oracle_hindsight": "Oracle (hindsight, unattainable)"}  # fmt: skip
BADGES = {  # label, outline colour
    "historical": ("Historical observation", "#5c5c5c"),
    "forecast": ("Forecast (past period, vs actual)", "#1b64be"),  # 5.8:1 on white
    "evaluation": ("Evaluation metric", "#00866c"),
    "simulated": ("SIMULATED scenario", "#c2570c"),
    "reference": ("Reference data", "#6a4ce2"),
}

CSS = """
<style>
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1400px; }
h1 { font-size: 1.55rem !important; font-weight: 650 !important; letter-spacing: -0.01em; color: #191919; }
h2 { font-size: 1.15rem !important; font-weight: 620 !important; color: #191919; margin-top: 0.6rem; }
h3 { font-size: 1.0rem !important; font-weight: 600 !important; color: #191919; }
.mp-sub { color: #5c5c5c; font-size: 0.92rem; margin: -0.4rem 0 0.8rem 0; }
.mp-badge { display: inline-block; padding: 1px 8px; margin: 0 6px 4px 0; border-radius: 4px;
            border: 1px solid var(--c); color: var(--c); font-size: 0.74rem; font-weight: 600;
            letter-spacing: 0.02em; background: #fff; }
.mp-source { color: #5c5c5c; font-size: 0.74rem; margin-top: -0.3rem; }
.mp-banner { border-left: 4px solid #c2570c; background: #fff7f0; padding: 0.6rem 0.9rem;
             color: #3d2410; font-size: 0.88rem; margin: 0.2rem 0 0.9rem 0; }
.mp-legend span { display: inline-block; width: 22px; height: 10px; margin-right: 1px; }
div[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 620; }
div[data-testid="stMetricLabel"] p { color: #5c5c5c; font-size: 0.82rem; }
section[data-testid="stSidebar"] { border-right: 1px solid #e6e6e6; }
</style>
"""

pio.templates["metropulse"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12, color=TEXT),
    colorway=SERIES, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    margin=dict(l=48, r=16, t=36, b=40), title=dict(font=dict(size=14), x=0, xanchor="left"),
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=TEXT2)),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=TEXT2)),
    legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
    hoverlabel=dict(bgcolor="white", font=dict(color=TEXT)),
))  # fmt: skip
pio.templates.default = "metropulse"


def page(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="mp-sub">{subtitle}</div>', unsafe_allow_html=True)


def badge(provenance: str, sources: list[str] | None = None) -> None:
    st.markdown(badge_html(provenance, sources), unsafe_allow_html=True)


def badge_html(provenance: str, sources: list[str] | None = None) -> str:
    """Badge markup. Sources arrive from the API (possibly over HTTP), so they are escaped."""
    label, colour = BADGES.get(provenance, (provenance, TEXT2))
    out = f'<span class="mp-badge" style="--c:{colour}">{escape(label)}</span>'
    if sources:
        out += f'<div class="mp-source">Source: {escape(", ".join(sources))}</div>'
    return out


def simulated_banner() -> None:
    st.markdown(
        '<div class="mp-banner"><b>Simulated scenarios.</b> Fleet supply, costs and capacities are assumptions; '
        "demand is historical completed trips. Results compare policies inside a model. They are not observed "
        "NYC wait times, savings, or causal effects.</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def api() -> Api:
    return Api()


@st.cache_data(ttl=600, show_spinner=False)
def get(path: str, **params: Any) -> Any:
    return api().get(path, **params)


def load(fn: Callable[[], Any], what: str) -> Any:
    """Loading state + a readable error state for any data call. Returns None on failure."""
    try:
        with st.spinner(f"Loading {what}..."):
            return fn()
    except ApiError as e:
        if e.status == 503:
            st.warning(f"{what.capitalize()} is unavailable: {e.detail}")
        else:
            st.error(f"Could not load {what} ({e.status}): {e.detail}")
    return None


def pick(options: list[Any], preferred: Any) -> int:
    """Index of `preferred` if available, else 0: defaults never assume a particular dataset."""
    return options.index(preferred) if preferred in options else 0


def years_available() -> list[int]:
    try:
        monthly = get("/volume/monthly")
    except ApiError:
        return []  # the caller's own load() shows why
    return sorted({int(r["month"][:4]) for r in monthly["rows"]})


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def demote(markdown: str) -> str:
    """Docs start at h1; inside a page they sit under the page title, so shift every heading down."""
    return re.sub(r"^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", markdown, flags=re.MULTILINE)


def table_view(df: Any, label: str) -> None:
    """Text alternative for a chart (screen readers, exact values): the data behind it."""
    with st.expander(f"{label}: table view"):
        st.dataframe(df, hide_index=True, width="stretch")
