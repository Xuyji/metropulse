"""PyDeck maps over the TLC taxi-zone polygons."""

from __future__ import annotations

import copy
import html
from collections.abc import Mapping
from typing import Any

import numpy as np
import pydeck as pdk
import streamlit as st

from metropulse.ui.theme import SEQ

VIEW = pdk.ViewState(latitude=40.705, longitude=-73.94, zoom=9.4, pitch=0)
NO_DATA = [235, 235, 235, 200]


def _rgb(hex_colour: str) -> list[int]:
    return [int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]


def quantile_bins(values: list[float], n: int = len(SEQ)) -> list[float]:
    """Edges for a sequential ramp; quantiles because zone volumes are very skewed."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)])
    if v.size == 0:
        return [0.0, 1.0]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n + 1)))
    return [float(e) for e in edges] if len(edges) > 1 else [float(edges[0]), float(edges[0]) + 1]


def colour_for(value: float | None, edges: list[float]) -> list[int]:
    if value is None or not np.isfinite(value):
        return NO_DATA
    k = int(np.clip(np.searchsorted(edges, value, side="right") - 1, 0, len(edges) - 2))
    k = round(k * (len(SEQ) - 1) / max(len(edges) - 2, 1))
    return [*_rgb(SEQ[k]), 215]


def prepare_features(geojson: dict[str, Any], values: Mapping[int, float | None], edges: list[float],
                     fmt: str) -> dict[str, Any]:  # fmt: skip
    """Copy of the zones with fill colour, display value, raw value and HTML-safe names per zone."""
    gj = copy.deepcopy(geojson)
    for f in gj["features"]:
        v = values.get(int(f["properties"]["LocationID"]))
        ok = v is not None and bool(np.isfinite(v))
        f["properties"]["fill"] = colour_for(v, edges)
        f["properties"]["value"] = fmt.format(v) if ok else "no data"
        f["properties"]["raw"] = float(v) if ok and v is not None else None  # sortable table
        # Tooltips render as HTML: zone names come from external data, so escape them.
        f["properties"]["zone_html"] = html.escape(str(f["properties"]["zone"]))
        f["properties"]["borough_html"] = html.escape(str(f["properties"]["borough"]))
    return gj


def choropleth(geojson: dict[str, Any], values: Mapping[int, float | None], label: str,
               fmt: str = "{:,.1f}", height: int = 520, extra_layers: list[pdk.Layer] | None = None,
               edges: list[float] | None = None) -> None:  # fmt: skip
    """Pass the same `edges` to maps shown side by side so a colour means the same value on both."""
    edges = edges or quantile_bins([v for v in values.values() if v is not None])
    gj = prepare_features(geojson, values, edges, fmt)
    layer = pdk.Layer("GeoJsonLayer", gj, pickable=True, stroked=True, filled=True,
                      get_fill_color="properties.fill", get_line_color=[255, 255, 255, 160],
                      line_width_min_pixels=0.5, auto_highlight=True)  # fmt: skip
    deck = pdk.Deck(layers=[layer, *(extra_layers or [])], initial_view_state=VIEW, map_style="light",
                    tooltip={"html": "<b>{zone_html}</b><br/>{borough_html}<br/>" + html.escape(label) + ": <b>{value}</b>",
                             "style": {"backgroundColor": "white", "color": "#191919", "fontSize": "12px"}})  # fmt: skip
    st.pydeck_chart(deck, height=height)
    legend(edges, label, fmt)
    table_view(gj, label)


def table_rows(geojson: dict[str, Any], label: str) -> list[dict[str, Any]]:
    """Map values as rows (numbers, so the table sorts numerically)."""
    return [{"Zone": f["properties"]["zone"], "Borough": f["properties"]["borough"], label: f["properties"]["raw"]}
            for f in geojson["features"]]  # fmt: skip


def table_view(geojson: dict[str, Any], label: str) -> None:
    """The map is a canvas that screen readers and keyboards cannot read; the same values as a table."""
    rows = table_rows(geojson, label)
    with st.expander(f"{label}: table view ({len(rows)} zones)"):
        st.dataframe(rows, hide_index=True, width="stretch")


def legend(edges: list[float], label: str, fmt: str) -> None:
    swatches = "".join(f'<span style="background:{c}"></span>' for c in SEQ)
    lo, hi = fmt.format(edges[0]), fmt.format(edges[-1])
    st.markdown(
        f'<div class="mp-legend" style="font-size:0.78rem;color:#5c5c5c">{html.escape(label)}: {lo} {swatches} {hi} '
        f'(quantile bins) &nbsp;<span style="background:rgb(235,235,235)"></span> no data</div>',
        unsafe_allow_html=True,
    )


def centroids(geojson: dict[str, Any]) -> dict[int, tuple[float, float]]:
    """Mean of each zone's outer-ring vertices: good enough to anchor flow arcs."""
    out = {}
    for f in geojson["features"]:
        pts = np.array([p for poly in f["geometry"]["coordinates"] for p in poly[0]])
        out[int(f["properties"]["LocationID"])] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    return out
