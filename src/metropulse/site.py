"""Static public dashboard: one self-contained HTML file built from compact, precomputed results.

`metropulse --profile study site` writes site/index.html. It needs no server, no JavaScript
library and none of the 17.56 GB raw data: every chart is inline SVG, every number is read from a
committed result file (named under each section), and the small interactive parts (zone picker,
tooltips) are plain JavaScript over a few hundred kB of embedded JSON.

Every section carries its provenance: historical observation, evaluation of a past period,
development-period experiment, or SIMULATED scenario.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.config import Settings
from metropulse.ops import run_metadata

BLUE, ORANGE, GREEN, GOLD = "#257de0", "#f47230", "#00b894", "#f2a600"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID, MUTED = "#191919", "#5c5c5c", "#e6e6e6", "#a3a3a3"
BADGES = {"historical": ("Historical observation", "#5c5c5c"),
          "evaluation": ("Evaluation of a past period", "#00866c"),
          "experiment": ("Development experiment (2024 data only)", "#1b64be"),
          "simulated": ("SIMULATED scenario", "#c2570c")}  # fmt: skip
MODEL_NAMES = {"seasonal_naive": "Seasonal naive", "hist_median_4wk": "4-week median",
               "poisson_glm": "Poisson GLM", "negbin_glm": "Negative binomial GLM",
               "lgb_default": "LightGBM (default)", "lgb_tuned": "LightGBM (tuned)",
               "lgb_tuned_refit": "LightGBM (tuned, quarterly refit)", "negbin_glm_refit": "NB GLM (quarterly refit)",
               "lgb_poisson": "LightGBM, Poisson loss", "lgb_spatial": "LightGBM + spatial pooling",
               "low_volume_specialist": "Low-volume specialist model", "middle_out": "Middle-out (borough share)",
               "shrink_half": "Blend: half middle-out"}  # fmt: skip
POLICY_NAMES = {"static_historical": "Static historical", "proportional": "Proportional to forecast",
                "point_forecast_opt": "Point-forecast LP", "uncertainty_aware_opt": "Scenario LP",
                "oracle_hindsight": "Oracle (hindsight, unattainable)"}  # fmt: skip
SEGMENTS = [("over_50_per_h", "≥ 50 trips/h"), ("10_50_per_h", "10–50"), ("1_10_per_h", "1–10"),
            ("under_1_per_h", "< 1")]  # fmt: skip
STRESS_NAMES = {"normal": "Normal days", "congestion_pricing_launch": "Congestion-pricing launch, Jan 2025",
                "thanksgiving_2025": "Thanksgiving 2025", "year_end_holidays_2025": "Year-end holidays 2025"}  # fmt: skip
INTERVAL_NAMES = {"static": "Static (in use at the time)", "holiday_aware": "Holiday-aware widening",
                  "recent_month": "Recent month only", "poisson_scaled": "Poisson-scaled"}  # fmt: skip
TARGET_BAND = (0.75, 0.85)  # acceptable coverage of an 80% interval in one zone (ADR-0016)
EXPLORER_ZONES = 12
EXPLORER_WINDOWS = [("A normal fortnight, March 2025", "2025-03-03", "2025-03-17"),
                    ("Thanksgiving week 2025", "2025-11-24", "2025-12-01")]  # fmt: skip


def esc(x: object) -> str:
    return html.escape(str(x), quote=True)


def badge(kind: str) -> str:
    label, color = BADGES[kind]
    return f'<span class="badge" style="border-color:{color};color:{color}">{esc(label)}</span>'


def source(*paths: str) -> str:
    return '<p class="src">Source: ' + ", ".join(f"<code>{esc(p)}</code>" for p in paths) + "</p>"


def pct(v: float, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%"


# ---------------------------------------------------------------- SVG charts


def hbars(rows: list[tuple[str, float, str]], fmt: Any, width: int = 640, color: str = BLUE,
          highlight: str | None = None, ref: float | None = None, ref_label: str = "") -> str:  # fmt: skip
    """Horizontal bars, one series, labels on every bar (few bars, values matter)."""
    lab_w, bar_h, gap = 220, 18, 10
    vmax = max(v for _, v, _ in rows) * 1.12 or 1.0
    plot_w = width - lab_w - 60
    h = len(rows) * (bar_h + gap) + 24
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" class="chart">']
    for i, (label, v, tip) in enumerate(rows):
        y = 8 + i * (bar_h + gap)
        w = max(plot_w * v / vmax, 1.0)
        fill = color if (highlight is None or label == highlight) else MUTED
        out.append(
            f'<text x="{lab_w - 8}" y="{y + 13}" text-anchor="end" class="lab">{esc(label)}</text>'
        )
        out.append(f'<g class="hov"><title>{esc(tip)}</title><rect x="{lab_w}" y="{y}" width="{w:.1f}" '
                   f'height="{bar_h}" rx="3" fill="{fill}"/></g>')  # fmt: skip
        out.append(f'<text x="{lab_w + w + 6:.1f}" y="{y + 13}" class="val">{esc(fmt(v))}</text>')
    if ref is not None:
        x = lab_w + plot_w * ref / vmax
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="2" y2="{h - 14}" class="refl"/>'
                   f'<text x="{x:.1f}" y="{h - 2}" text-anchor="middle" class="tick">{esc(ref_label)}</text>')  # fmt: skip
    out.append("</svg>")
    return "".join(out)


def interval_plot(
    rows: list[dict[str, Any]], width: int = 640, lo: float = 0.5, hi: float = 1.2
) -> str:
    """Point + marginal 95% (thick) + simultaneous (thin) intervals for ratios; 1.0 = no difference."""
    lab_w, row_h = 330, 30
    plot_w = width - lab_w - 20
    h = len(rows) * row_h + 34

    def sx(v: float) -> float:
        return lab_w + plot_w * (min(max(v, lo), hi) - lo) / (hi - lo)

    out = [f'<svg viewBox="0 0 {width} {h}" role="img" class="chart">']
    for t in np.arange(math.ceil(lo * 10) / 10, hi + 1e-9, 0.1):
        x = sx(float(t))
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{h - 22}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{h - 8}" text-anchor="middle" class="tick">{t:.1f}</text>')  # fmt: skip
    x1 = sx(1.0)
    out.append(f'<line x1="{x1:.1f}" x2="{x1:.1f}" y1="4" y2="{h - 22}" class="refl"/>')
    for i, r in enumerate(rows):
        y = 18 + i * row_h
        tip = (f"{r['label']}: ratio {r['ratio']:.3f}; 95% {r['ci_low']:.3f}–{r['ci_high']:.3f}; "
               f"simultaneous {r['fw_ci_low']:.3f}–{r['fw_ci_high']:.3f}")  # fmt: skip
        out.append(
            f'<text x="{lab_w - 10}" y="{y + 4}" text-anchor="end" class="lab">{esc(r["label"])}</text>'
        )
        out.append(f'<g class="hov"><title>{esc(tip)}</title>'
                   f'<line x1="{sx(r["fw_ci_low"]):.1f}" x2="{sx(r["fw_ci_high"]):.1f}" y1="{y}" y2="{y}" stroke="{MUTED}" stroke-width="2"/>'
                   f'<line x1="{sx(r["ci_low"]):.1f}" x2="{sx(r["ci_high"]):.1f}" y1="{y}" y2="{y}" stroke="{BLUE}" stroke-width="5" stroke-linecap="round"/>'
                   f'<circle cx="{sx(r["ratio"]):.1f}" cy="{y}" r="5" fill="#fff" stroke="{TEXT}" stroke-width="2"/></g>')  # fmt: skip
    out.append("</svg>")
    return "".join(out)


def choropleth(geo: dict[str, Any], values: dict[int, float], fmt: Any, title: str,
               width: int = 460, height: int = 470) -> str:  # fmt: skip
    """Zones as SVG paths (rounded to whole pixels, consecutive duplicates dropped), coloured by
    quantile bins of `values`; zones without a value are hatched grey."""
    pts = [c for f in geo["features"] for poly in _polys(f["geometry"]) for c in poly[0]]
    lons, lats = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    kx = math.cos(math.radians(40.7))
    sx = (width - 10) / ((lons.max() - lons.min()) * kx)
    sy = (height - 10) / (lats.max() - lats.min())
    s = min(sx, sy)
    vals = np.array([v for v in values.values() if np.isfinite(v)])
    edges = np.quantile(vals, np.linspace(0, 1, len(SEQ) + 1))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" class="map">',
           '<defs><pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           f'<line x1="0" y1="0" x2="0" y2="4" stroke="{MUTED}" stroke-width="1"/></pattern></defs>']  # fmt: skip
    for f in geo["features"]:
        z = int(f["properties"]["LocationID"])
        v = values.get(z, float("nan"))
        if np.isfinite(v):
            k = int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(SEQ) - 1))
            fill = SEQ[k]
        else:
            fill = "url(#hatch)"
        d = []
        for poly in _polys(f["geometry"]):
            ring, last = [], None
            for lon, lat in poly[0]:
                p = (
                    round(5 + (lon - lons.min()) * kx * s),
                    round(height - 5 - (lat - lats.min()) * s),
                )
                if p != last:
                    ring.append(f"{p[0]},{p[1]}")
                    last = p
            if len(ring) >= 3:
                d.append("M" + "L".join(ring) + "Z")
        name = f["properties"].get("zone", z)
        label = f"{name} ({f['properties'].get('borough', '')}): " + (
            fmt(v) if np.isfinite(v) else "no value"
        )
        out.append(
            f'<path d="{"".join(d)}" fill="{fill}" class="zone"><title>{esc(label)}</title></path>'
        )
    out.append("</svg>")
    legend = "".join(
        f'<span class="sw" style="background:{c}"></span>{esc(fmt(edges[i]))}–{esc(fmt(edges[i + 1]))} '
        for i, c in enumerate(SEQ)
    )
    return (
        out[0]
        + "".join(out[1:])
        + f'<div class="legend">{legend}<span class="sw hatch"></span>no value</div>'
    )


def _polys(geom: dict[str, Any]) -> list[Any]:
    return list(geom["coordinates"]) if geom["type"] == "MultiPolygon" else [geom["coordinates"]]


def table(df: pd.DataFrame, num_fmt: dict[str, Any] | None = None) -> str:
    num_fmt = num_fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            txt = (
                num_fmt[c](v)
                if c in num_fmt and isinstance(v, int | float) and np.isfinite(v)
                else v
            )
            cells.append(
                f'<td class="{"num" if isinstance(v, int | float) else ""}">{esc(txt)}</td>'
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


# ---------------------------------------------------------------- sections


def _research(settings: Settings) -> Path:
    return settings.paths.reports_dir / "generated" / "actual" / settings.profile / "research"


def build_site(settings: Settings, geo: dict[str, Any], out: Path) -> Path:
    res = _research(settings)
    exp = res.parent / "experiments"
    fleetw = (
        settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "fleet_windows"
    )
    serving = settings.paths.data_dir / "serving" / settings.profile
    wh = json.loads((res.parent / "warehouse_run.json").read_text("utf-8"))
    horizon = pd.read_csv(res / "final_horizon.csv")
    comps = pd.read_csv(res / "final_comparisons.csv")
    segment = pd.read_csv(res / "final_segment.csv")
    stress = pd.read_csv(res / "final_stress.csv")
    zone = pd.read_csv(res / "final_zone.csv")
    # The adopted intervals come from the Phase 4 study, which has its own profile (ADR-0016).
    phase4 = settings.paths.reports_dir / "generated" / "actual" / "extended" / "phase4"
    cover = pd.read_csv(phase4 / "zone_coverage.csv").set_index("zone")
    pooled_cover = float((cover["cov_80"] * cover["rows"]).sum() / cover["rows"].sum())
    off_target = float((~cover["cov_80"].between(*TARGET_BAND)).mean())
    zstats = pd.read_parquet(serving / "zone_stats.parquet")

    lgb1 = horizon[(horizon["model"] == "lgb_tuned") & (horizon["horizon"] == 1)]["wape"].iloc[0]
    head = comps[
        (comps["horizon"] == "all")
        & (comps["model"] == "lgb_tuned")
        & (comps["reference"] == "seasonal_naive")
    ].iloc[0]
    kpis = [("Accepted trips, 2023–2025", f"{wh['accepted_rows']:,}", "historical"),  # of input_rows records
            ("Forecast error, 1 h ahead (WAPE, 2025)", pct(lgb1), "evaluation"),
            ("Error vs seasonal-naive baseline", f"{head['ratio']:.3f}× (95% CI {head['ci_low']:.3f}–{head['ci_high']:.3f})", "evaluation"),
            (f"80% band coverage, 2025, all zones pooled ({pct(off_target, 0)} of zones fall outside 75–85%)",
             pct(pooled_cover), "evaluation")]  # fmt: skip
    kpi_html = "".join(f'<div class="kpi"><div class="kl">{esc(k)}</div><div class="kv">{esc(v)}</div>{badge(b)}</div>'
                       for k, v, b in kpis)  # fmt: skip

    weighted = (horizon["mae"] * horizon["n"]).groupby(horizon["model"]).sum()
    pooled = (weighted / horizon.groupby("model")["n"].sum()).to_dict()
    order = [m for m in MODEL_NAMES if m in set(horizon["model"]) and not m.endswith("_refit")]
    wape_rows = []
    for m in order:
        part = horizon[horizon["model"] == m].set_index("horizon")["wape"]
        wape_rows.append((MODEL_NAMES[m], float(part.get(1, np.nan)),
                          f"{MODEL_NAMES[m]}: WAPE 1 h {pct(part.get(1, np.nan))}, 6 h {pct(part.get(6, np.nan))}, "
                          f"24 h {pct(part.get(24, np.nan))}; pooled MAE {pooled[m]:.2f} trips"))  # fmt: skip
    wape_rows.sort(key=lambda r: -r[1])
    acc_tab = horizon[horizon["model"].isin(order)].pivot(
        index="model", columns="horizon", values="wape"
    )
    acc_tab = acc_tab.reindex(order).reset_index()
    acc_tab["model"] = acc_tab["model"].map(MODEL_NAMES)
    acc_tab.columns = ["Model", "WAPE 1 h", "WAPE 6 h", "WAPE 24 h"]

    picks = [("lgb_tuned", "seasonal_naive"), ("lgb_tuned", "hist_median_4wk"), ("lgb_tuned", "negbin_glm"),
             ("lgb_tuned", "lgb_default"), ("poisson_glm", "hist_median_4wk"), ("lgb_tuned_refit", "lgb_tuned")]  # fmt: skip
    crow = []
    for m, r in picks:
        c = comps[(comps["horizon"] == "all") & (comps["model"] == m) & (comps["reference"] == r)]
        if len(c):
            c0 = c.iloc[0]
            crow.append({"label": f"{MODEL_NAMES[m]} vs {MODEL_NAMES[r]}", **{k: float(c0[k]) for k in
                         ("ratio", "ci_low", "ci_high", "fw_ci_low", "fw_ci_high")}})  # fmt: skip

    seg = segment[segment["model"] == "lgb_tuned"].set_index("segment").to_dict("index")
    seg_rows = [(lab, float(seg[s]["wape"]), f"{lab}: WAPE {pct(float(seg[s]['wape']))}, MAE {float(seg[s]['mae']):.2f} "
                 f"trips, {int(seg[s]['n']):,} forecasts") for s, lab in SEGMENTS if s in seg]  # fmt: skip
    st = stress.pivot(index="stress", columns="model", values="wape")
    stress_rows = [(STRESS_NAMES.get(s, s.replace("_", " ")), float(st.loc[s, "lgb_tuned"]),
                    f"{s}: tuned LightGBM {pct(st.loc[s, 'lgb_tuned'])}, seasonal naive {pct(st.loc[s, 'seasonal_naive'])}")
                   for s in st.index]  # fmt: skip

    trips = zstats[zstats["year"] == zstats["year"].max()].set_index("zone")["mean_trips"].to_dict()
    zw = zone[zone["model"] == "lgb_tuned"].set_index("zone")["wape"]
    zw = zw[np.isfinite(zw)].clip(upper=1.0).to_dict()
    map_demand = choropleth(
        geo,
        {int(k): float(v) for k, v in trips.items()},
        lambda v: f"{v:,.1f}",
        "Mean trips per hour, 2025",
    )
    map_error = choropleth(
        geo,
        {int(k): float(v) for k, v in zw.items()},
        lambda v: pct(v, 0),
        "Tuned LightGBM WAPE by zone, 2025",
    )

    bands = settings.paths.data_dir / "gold" / "extended" / "phase4" / "bands_1h.parquet"
    explorer = _explorer_data(bands, cover, geo)
    sections = [
        ("summary", "", _summary_html(kpi_html, wh)),
        (
            "accuracy",
            "Forecast accuracy in 2025",
            badge("evaluation")
            + "<p>Hourly completed trips per taxi zone, forecast 1, 6 and 24 hours ahead. 2025 was held out during all "
            "model development and scored once; later work treats it as a historical benchmark, not a fresh test.</p>"
            + hbars(wape_rows, lambda v: pct(v), highlight="LightGBM (tuned)")
            + "<p class='cap'>WAPE at 1 hour (lower is better). Hover a bar for 6 h, 24 h and MAE.</p>"
            + "<details><summary>Table: WAPE by horizon</summary>"
            + table(acc_tab, {c: (lambda v: pct(v)) for c in acc_tab.columns[1:]})
            + "</details>"
            + source("reports/generated/actual/study/research/final_horizon.csv"),
        ),
        (
            "comparisons",
            "Is the improvement real?",
            badge("evaluation")
            + "<p>Ratio of summed absolute errors over 365 days of 2025 (below 1 = the first model is better). Thick blue: "
            "95% block-bootstrap interval over days. Thin grey: simultaneous interval corrected for the 19 headline comparisons.</p>"
            + interval_plot(crow)
            + source("reports/generated/actual/study/research/final_comparisons.csv"),
        ),
        (
            "where",
            "Where forecasts struggle",
            badge("evaluation")
            + "<h3>By zone volume (mean trips per hour in the training window)</h3>"
            + hbars(seg_rows, lambda v: pct(v, 0))
            + "<p class='cap'>Relative error explodes in near-empty zones: where a zone sees about one trip an hour, "
            "being off by a single trip is a 100% error. The development experiments below test how much of that "
            "error is reducible.</p>"
            + "<h3>Holidays and the congestion-pricing launch vs normal days</h3>"
            + hbars(stress_rows, lambda v: pct(v))
            + source("final_segment.csv", "final_stress.csv"),
        ),
        (
            "maps",
            "The city at a glance",
            "<div class='two'><div><h3>Mean trips per hour, 2025 "
            + badge("historical")
            + "</h3>"
            + map_demand
            + "</div><div><h3>Forecast error by zone (WAPE, capped at 100%) "
            + badge("evaluation")
            + "</h3>"
            + map_error
            + "</div></div>"
            + source(
                "data/serving/study/zone_stats.parquet",
                "reports/generated/actual/study/research/final_zone.csv",
            ),
        ),
        (
            "explorer",
            "Forecast vs actual, one zone",
            badge("evaluation")
            + "<p>Tuned LightGBM 1-hour-ahead forecasts against what happened, with the adopted 80% band. "
            "The band should contain the actual value in about 80% of hours. Pick a zone and period.</p>"
            f"<p class='note'><b>What this sample covers:</b> {len(explorer['zones'])} of {len(cover)} zones, "
            "spaced evenly from busiest to quietest, in two periods of 2025, one hour ahead. These are past "
            "forecasts, not live ones. The band method was chosen using this same year, so this is development "
            "evidence.</p>"
            + "<div class='ctl'><label>Zone <select id='zsel'></select></label> <label>Period <select id='wsel'></select></label></div>"
            + "<p id='excov' class='cov' role='status'></p>"
            + "<svg id='ex' viewBox='0 0 900 260' class='chart' role='img' aria-label='Forecast versus actual'></svg>"
            + "<div class='legend'><span class='sw' style='background:#cfe3fb'></span>80% band "
            f"<span class='ln' style='background:{BLUE}'></span>forecast <span class='ln' style='background:{TEXT}'></span>actual</div>"
            + source(
                "reports/generated/actual/extended/phase4/zone_coverage.csv",
                "data/gold/extended/phase4/bands_1h.parquet (not committed)",
            ),
        ),
        ("experiments", "Development experiments (2024 only)", _experiments_html(exp)),
        ("fleet", "Simulated fleet allocation", _fleet_html(fleetw)),
        ("method", "Method and limits", _method_html()),
    ]
    body = "".join(f'<section id="{sid}">' + (f"<h2>{esc(t)}</h2>" if t else "") + content + "</section>"
                   for sid, t, content in sections)  # fmt: skip
    meta = run_metadata(settings)
    page = PAGE.format(
        body=body,
        data=safe_json(explorer),
        commit=esc(
            (meta["commit"] or "uncommitted")[:7]
            + (" with uncommitted changes" if meta["dirty"] else "")
        ),
        generated=esc(meta["generated_at"]),
        blue=BLUE,
        text=TEXT,
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def _summary_html(kpi_html: str, wh: dict[str, Any]) -> str:
    return (
        "<p class='lede'>Can you predict hourly ride-hail demand in each of New York City's 263 taxi zones, and would "
        "better forecasts change where vehicles should wait? MetroPulse answers the first question on "
        f"{wh['accepted_rows'] / 1e6:,.1f} million accepted Uber and Lyft trips (NYC TLC, 2023–2025; "
        f"{wh['rejected_rows']:,} of {wh['input_rows']:,} records rejected for an unknown pickup zone or time) and the second in an "
        "explicitly simulated fleet model.</p>"
        f"<div class='kpis'>{kpi_html}</div>"
        "<p class='note'>Historical replay of public data published after the fact. Fleet results are simulated "
        "under assumed supply and costs. Nothing here is a live system or a measured business outcome.</p>"
    )


def noise_floor_sentence(floor: float, model_mae: float) -> str:
    """Describe the Poisson floor with its assumptions; the share is computed, never asserted."""
    share = floor / model_mae if model_mae > 0 else float("nan")
    return (f"Approximate noise floor: if the tuned model's forecast were the true mean and hourly counts were "
            f"Poisson, no forecast could have an MAE below {floor:.2f} trips; the model's MAE is {model_mae:.2f}, "
            f"so about {pct(share, 0)} of its error would be pure chance under those assumptions. Real counts are "
            "more variable than Poisson, so the true floor is likely higher.")  # fmt: skip


def safe_json(obj: object) -> str:
    """JSON for embedding inside <script>: '<' is escaped so text from data can never close the tag."""
    return json.dumps(obj, separators=(",", ":")).replace("<", r"\u003c")


def _experiments_html(exp: Path) -> str:
    if not (exp / "low_volume_point.csv").exists():
        return badge("experiment") + "<p>These experiments have not been run for this build.</p>"
    pt = pd.read_csv(exp / "low_volume_point.csv")
    cmp_ = pd.read_csv(exp / "low_volume_comparisons.csv")
    summ = json.loads((exp / "summary.json").read_text("utf-8"))
    low = pt[pt["slice"].str.startswith("low")].copy()
    floor = float(low["poisson_noise_mae_floor"].iloc[0])
    low = low.assign(Model=low["model"].map(MODEL_NAMES).fillna(low["model"]))
    c_low = cmp_[cmp_["slice"].str.startswith("low")].set_index("model")
    low["ratio"] = low["model"].map(c_low["ratio"]).where(low["model"] != "lgb_tuned", 1.0)
    low["simultaneous interval"] = low["model"].map(
        lambda m: (
            f"{c_low.loc[m, 'fw_ci_low']:.3f}–{c_low.loc[m, 'fw_ci_high']:.3f}"
            if m in c_low.index
            else "reference"
        )
    )
    t1 = low[["Model", "mae", "wape", "bias", "ratio", "simultaneous interval"]].rename(
        columns={
            "mae": "MAE (trips)",
            "wape": "WAPE",
            "bias": "Bias",
            "ratio": "MAE ratio vs tuned LightGBM",
        }
    )
    adopted = summ.get("point", {}).get("adopted", [])
    verdict = (
        "No variant met the pre-registered adoption rule, so the forecasting model is unchanged."
        if not adopted
        else "Adopted under the pre-registered rule: "
        + ", ".join(MODEL_NAMES.get(a, a) for a in adopted)
        + "."
    )
    ref_mae = float(low.loc[low["model"] == "lgb_tuned", "mae"].iloc[0])
    html_ = (badge("experiment") + "<p>Selection folds 2024-08/10/12, zones averaging under 10 trips/h. "
             + esc(noise_floor_sentence(floor, ref_mae)) + f" {esc(verdict)}</p>"
             + table(t1, {"MAE (trips)": lambda v: f"{v:.3f}", "WAPE": lambda v: pct(v), "Bias": lambda v: f"{v:+.3f}",
                          "MAE ratio vs tuned LightGBM": lambda v: f"{v:.3f}"})
             + source("reports/generated/actual/study/experiments/low_volume_point.csv", "low_volume_comparisons.csv"))  # fmt: skip
    if (exp / "interval_calibration_summary.csv").exists():
        iv = pd.read_csv(exp / "interval_calibration_summary.csv")
        iv = iv[iv["slice"].isin(["all", "near holiday", "normal days"])]
        piv = iv.pivot(index="method", columns="slice", values="coverage").reset_index()
        piv = piv.merge(
            iv[iv["slice"] == "all"][["method", "mean_width", "mean_interval_score"]], on="method"
        )
        piv.columns = [
            "Method",
            "Coverage: all",
            "Coverage: near holiday",
            "Coverage: normal days",
            "Mean width",
            "Interval score",
        ]
        piv["Method"] = piv["Method"].map(INTERVAL_NAMES).fillna(piv["Method"])
        chosen = INTERVAL_NAMES.get(summ.get("intervals", {}).get("chosen", "static"), "static")
        html_ += ("<h3>Interval calibration, 11 evaluated months (Feb–Dec 2024)</h3><p>Each month's 80% band is calibrated only on "
                  f"earlier months. Chosen under the pre-registered rule: <b>{esc(chosen)}</b>.</p>"
                  + table(piv, {c: (lambda v: pct(v)) for c in piv.columns[1:4]} | {"Mean width": lambda v: f"{v:.1f}",
                                                                                    "Interval score": lambda v: f"{v:.2f}"})
                  + source("reports/generated/actual/study/experiments/interval_calibration_summary.csv"))  # fmt: skip
    return html_


def _fleet_html(d: Path) -> str:
    head = ("<div class='sim'><b>SIMULATED.</b> Supply, costs and capacities are assumptions; demand is historical "
            "completed trips (a lower bound on true demand). These numbers compare policies inside a model. They are "
            "not NYC wait times, savings, or causal effects.</div>")  # fmt: skip
    if not (d / "policy_intervals.csv").exists():
        return (
            badge("simulated")
            + head
            + "<p>The multi-window study has not been run for this build.</p>"
        )
    ints = pd.read_csv(d / "policy_intervals.csv")
    meta = (
        json.loads((d / "run.json").read_text("utf-8"))
        if (d / "run.json").exists()
        else {"windows": []}
    )
    order = [w["window"] for w in meta["windows"]]
    starts = {w["window"]: w["days"][0] for w in meta["windows"]}
    u = ints[ints["metric"] == "unmet_rate"]

    def cell(r: Any) -> str:
        return f"{100 * r['diff_vs_point_forecast_opt']:+.2f} [{100 * r['diff_ci_low']:+.2f}, {100 * r['diff_ci_high']:+.2f}]"

    rows = []
    for w in order:
        part = u[(u["group"] == "window") & (u["value"] == w)].set_index("policy").to_dict("index")
        rows.append({"Window": w.replace("_", " "), "Starts": starts[w], "Days": int(part["point_forecast_opt"]["days"]),
                     "Unmet, point-forecast LP": pct(float(part["point_forecast_opt"]["mean"])),
                     "Static minus point LP (points)": cell(part["static_historical"]),
                     "Scenario LP minus point LP (points)": cell(part["uncertainty_aware_opt"])})  # fmt: skip
    slices = []
    labels = {
        "all windows": "All windows",
        "day type": "Day type",
        "demand regime": "Demand tercile",
    }
    for g in ("all windows", "day type", "demand regime"):
        for v, part in u[u["group"] == g].groupby("value", sort=False):
            p = part.set_index("policy").to_dict("index")
            name = labels[g] if g == "all windows" else f"{labels[g]}: {v}"
            slices.append({"Slice": name, "Days": int(p["point_forecast_opt"]["days"]),
                           "Static minus point LP (points)": cell(p["static_historical"]),
                           "Scenario LP minus point LP (points)": cell(p["uncertainty_aware_opt"])})  # fmt: skip
    return (
        badge("simulated")
        + head
        + "<p>Five policies on 91 simulated days in seven windows (fall 2024 to fall 2025). Every policy sees the same "
        "demand and the same scenario draws each day; differences are paired by day with 95% bootstrap intervals "
        "(below 0 = fewer trips unserved than the point-forecast LP). The fleet is sized for each window's own "
        "calibration period, so compare policies within a window, not unmet levels across windows.</p>"
        + "<h3>By window</h3>"
        + table(pd.DataFrame(rows))
        + "<p class='cap'>"
        + esc(fleet_summary(u, order))
        + "</p>"
        + "<h3>By day type and demand level</h3>"
        + table(pd.DataFrame(slices))
        + source("reports/generated/synthetic/study/fleet_windows/policy_intervals.csv", "run.json")
    )


def fleet_summary(u: pd.DataFrame, order: list[str]) -> str:
    """Caption computed from the paired intervals: where each comparison is clearly better or worse."""
    w = u[u["group"] == "window"]

    def where(policy: str, sign: int) -> list[str]:
        p = w[w["policy"] == policy]
        hit = p[(p["diff_ci_high"] < 0)] if sign < 0 else p[(p["diff_ci_low"] > 0)]
        return [v.replace("_", " ") for v in order if v in set(hit["value"])]

    static_worse, static_better = where("static_historical", +1), where("static_historical", -1)
    scen_better, scen_worse = where("uncertainty_aware_opt", -1), where("uncertainty_aware_opt", +1)

    def names(x: list[str]) -> str:
        return ", ".join(x) if x else "none"

    return (f"The point-forecast LP leaves fewer trips unserved than a static allocation in {len(static_worse)} of "
            f"{len(order)} windows; static allocation is better in: {names(static_better)}. The scenario LP is better "
            f"than the point-forecast LP in: {names(scen_better)}; worse in: {names(scen_worse)} "
            "(95% intervals entirely on one side of 0). The optimizer's forecast is a 4-week median, which "
            "misses holiday demand.")  # fmt: skip


def _method_html() -> str:
    items = [
        "Features use only data up to the forecast hour, as an operator with its own live trip feed would. The public "
        "files are published monthly, so a public-data-only forecaster could not do this in real time.",
        "Tuning (2024-02/04/06) and model selection (2024-08/10/12) used disjoint rolling-origin folds; 2025 was scored "
        "once at the end. Comparisons use a block bootstrap over days with a multiple-comparison correction.",
        "Data: completed trips only (no unserved requests, no vehicle supply), Uber and Lyft only. Pooled metrics are "
        "dominated by busy zones; Staten Island and near-empty zones are hardest.",
        "Code, tests, full reports and the reproduction record: github.com/Xuyji/metropulse.",
    ]
    return "<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def _explorer_data(bands: Path, cover: pd.DataFrame, geo: dict[str, Any]) -> dict[str, Any]:
    names = {int(f["properties"]["LocationID"]): f"{f['properties'].get('zone')} ({f['properties'].get('borough')})"
             for f in geo["features"]}  # fmt: skip
    ranked = cover.sort_values("mean_trips", ascending=False).index.tolist()
    picks = [ranked[int(i)] for i in np.linspace(0, len(ranked) - 1, EXPLORER_ZONES).round()]
    fc = pd.read_parquet(bands, filters=[("zone", "in", picks)])
    data: dict[str, Any] = {
        "zones": [
            {
                "id": int(z),
                "name": names.get(int(z), str(z)),
                "cov": round(100 * float(cover.loc[z, "cov_80_1h"]), 1),
            }
            for z in picks
        ],
        "target": [round(100 * b) for b in TARGET_BAND],
        "windows": [],
        "series": {},
    }
    for label, start, end in EXPLORER_WINDOWS:
        data["windows"].append({"label": label, "start": start})
        part = fc[(fc["target_time"] >= start) & (fc["target_time"] < end)]
        for z in part["zone"].unique():
            g = part[part["zone"] == z].sort_values("target_time")
            seen = g[g["target"].notna()]
            data["series"][f"{int(z)}|{start}"] = {
                # counted before rounding, which moves quiet zones by up to 3 points
                "n": len(seen), "hit": int(seen["target"].between(seen["lo"], seen["hi"]).sum()),
                "t": g["target_time"].dt.strftime("%m-%d %H:00").tolist(),
                "y": [None if not np.isfinite(v) else round(float(v), 1) for v in g["target"]],
                "f": [round(float(v), 1) for v in g["pred"]],
                "lo": [round(float(v), 1) for v in g["lo"]], "hi": [round(float(v), 1) for v in g["hi"]]}  # fmt: skip
    return data


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MetroPulse: NYC ride-hail demand forecasting and simulated fleet allocation</title><link rel="icon" href="data:,">
<style>
:root{{--t:#191919;--t2:#5c5c5c;--g:#e6e6e6;--b:#257de0}}
*{{box-sizing:border-box}} body{{margin:0;font:15px/1.55 Inter,"Segoe UI",system-ui,sans-serif;color:var(--t);background:#fff}}
main{{max-width:980px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}}
h2{{font-size:20px;margin:42px 0 8px}} h3{{font-size:15px;margin:18px 0 6px}} p{{margin:8px 0}} code{{font-size:12px}}
.sub{{color:var(--t2);margin:0 0 18px}} .lede{{font-size:17px}} .note,.cap,.src{{color:var(--t2);font-size:13px}}
.badge{{display:inline-block;border:1.5px solid;border-radius:4px;padding:1px 7px;font-size:12px;font-weight:600;margin:4px 0}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:16px 0}}
.kpi{{border:1px solid var(--g);border-radius:8px;padding:12px 14px}} .kl{{color:var(--t2);font-size:13px}} .kv{{font-size:22px;font-weight:650;margin:4px 0}}
.chart{{width:100%;height:auto}} .map{{width:100%;height:auto}} .lab{{font-size:12px;fill:var(--t)}} .val,.tick{{font-size:11px;fill:var(--t2)}}
.grid{{stroke:var(--g)}} .refl{{stroke:var(--t2);stroke-dasharray:3 3}} .hov:hover rect,.hov:hover line{{opacity:.8}}
.zone{{stroke:#fff;stroke-width:.6}} .zone:hover{{stroke:var(--t);stroke-width:1.2}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:24px}} @media(max-width:760px){{.two{{grid-template-columns:1fr}}}}
.legend{{font-size:12px;color:var(--t2);margin:6px 0}} .sw{{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px -2px 8px}}
.sw.hatch{{background:repeating-linear-gradient(45deg,#a3a3a3 0 1px,#fff 1px 4px)}} .ln{{display:inline-block;width:16px;height:2px;margin:0 4px 3px 10px}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}} th,td{{padding:5px 8px;border-bottom:1px solid var(--g);text-align:left}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}} th{{color:var(--t2);font-weight:600}}
.sim{{border-left:4px solid #c2570c;background:#fff7f0;padding:10px 14px;font-size:14px;margin:8px 0}}
.cov{{border-left:4px solid var(--g);padding:6px 12px;font-size:14px}} .cov.off{{border-color:#c2570c;background:#fff7f0}}
.ctl{{margin:8px 0}} select{{font:inherit;padding:3px 6px;margin-right:12px;max-width:100%}} .src code{{overflow-wrap:anywhere}} details{{margin:8px 0}} summary{{cursor:pointer;color:var(--t2)}}
nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--g);padding:8px 0;font-size:13px;z-index:2}} nav a{{color:var(--t2);margin-right:14px;text-decoration:none}}
footer{{color:var(--t2);font-size:12px;margin-top:40px;border-top:1px solid var(--g);padding-top:10px}}
</style></head><body><main>
<h1>MetroPulse</h1><p class="sub">Forecasting NYC ride-hail demand, and a simulated look at where vehicles should wait</p>
<nav><a href="#accuracy">Accuracy</a><a href="#comparisons">Significance</a><a href="#where">Weak spots</a><a href="#maps">Maps</a><a href="#explorer">Explorer</a><a href="#experiments">Experiments</a><a href="#fleet">Simulation</a><a href="#method">Method</a></nav>
{body}
<footer>Built from committed result files at commit {commit}, {generated}. Public NYC TLC data; not affiliated with the TLC, Uber or Lyft.</footer>
</main>
<script id="exdata" type="application/json">{data}</script>
<script>
(function(){{
const D=JSON.parse(document.getElementById('exdata').textContent), zs=document.getElementById('zsel'), ws=document.getElementById('wsel'), svg=document.getElementById('ex');
D.zones.forEach(z=>zs.add(new Option(z.name,z.id))); D.windows.forEach(w=>ws.add(new Option(w.label,w.start)));
const NS='http://www.w3.org/2000/svg';
function el(n,a){{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e}}
function cover(s){{
  const z=D.zones.find(z=>z.id==zs.value), p=document.getElementById('excov'), [a,b]=D.target, off=z.cov<a||z.cov>b;
  p.className=off?'cov off':'cov';
  p.textContent=(off?'Warning: do not read this as an 80% band. ':'')+z.name+': the band contained '+z.cov.toFixed(1)+'% of hours in 2025'
    +(off?(z.cov<a?', so it is too narrow here':', so it is wider than needed here'):', close to its 80% target')
    +'. In the period shown: '+(s.n?Math.round(100*s.hit/s.n)+'% of '+s.n+' hours.':'no data.');
}}
function draw(){{
  const s=D.series[zs.value+'|'+ws.value]; svg.innerHTML=''; if(!s){{return}} cover(s);
  const W=900,H=260,L=46,R=10,T=10,B=28,n=s.t.length, vals=s.hi.concat(s.y.filter(v=>v!==null));
  const ymax=Math.max(1,...vals)*1.05, x=i=>L+(W-L-R)*i/Math.max(n-1,1), y=v=>H-B-(H-T-B)*v/ymax;
  for(let k=0;k<=4;k++){{const v=ymax*k/4;svg.append(el('line',{{x1:L,x2:W-R,y1:y(v),y2:y(v),class:'grid'}}));const t=el('text',{{x:L-6,y:y(v)+4,'text-anchor':'end',class:'tick'}});t.textContent=Math.round(v);svg.append(t)}}
  let band='M'+s.hi.map((v,i)=>x(i)+','+y(v)).join('L')+'L'+s.lo.map((v,i)=>x(n-1-i)+','+y(s.lo[n-1-i])).join('L')+'Z';
  svg.append(el('path',{{d:band,fill:'#cfe3fb'}}));
  svg.append(el('polyline',{{points:s.f.map((v,i)=>x(i)+','+y(v)).join(' '),fill:'none',stroke:'{blue}','stroke-width':2}}));
  let d='',pen=false; s.y.forEach((v,i)=>{{if(v===null){{pen=false;return}} d+=(pen?'L':'M')+x(i)+','+y(v); pen=true}});
  svg.append(el('path',{{d:d,fill:'none',stroke:'{text}','stroke-width':1.5}}));
  for(let i=0;i<n;i+=24){{const t=el('text',{{x:x(i),y:H-8,'text-anchor':'middle',class:'tick'}});t.textContent=s.t[i].slice(0,5);svg.append(t)}}
  const hl=el('line',{{y1:T,y2:H-B,stroke:'#999','stroke-width':1,visibility:'hidden'}}), tip=el('text',{{x:W-R,y:T+12,'text-anchor':'end',class:'lab'}}); svg.append(hl,tip);
  svg.onmousemove=e=>{{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)*W/r.width,i=Math.max(0,Math.min(n-1,Math.round((px-L)/(W-L-R)*(n-1))));
    hl.setAttribute('x1',x(i));hl.setAttribute('x2',x(i));hl.setAttribute('visibility','visible');
    tip.textContent=s.t[i]+'  actual '+(s.y[i]===null?'n/a':s.y[i])+'  forecast '+s.f[i]+'  band '+s.lo[i]+'–'+s.hi[i]}};
  svg.onmouseleave=()=>{{hl.setAttribute('visibility','hidden');tip.textContent=''}};
}}
zs.onchange=draw; ws.onchange=draw; draw();
}})();
</script></body></html>
"""


def build(settings: Settings, out: Path) -> Path:
    from metropulse.serving import zones_geojson

    geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
    return build_site(settings, geo, out)
