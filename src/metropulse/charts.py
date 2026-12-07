"""Static report figures (PNG). Palette and mark rules follow the dataviz reference instance:
fixed categorical slot order, one y-axis per chart, recessive grid, text in neutral inks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import date2num
from matplotlib.figure import Figure

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {"seasonal_naive": "Seasonal naive", "hist_median_4wk": "4-week median",
          "poisson_glm": "Poisson GLM", "negbin_glm": "Neg. binomial GLM",
          "lgb_default": "LightGBM (default)", "lgb_tuned": "LightGBM (tuned)",
          "lgb_tuned_refit": "LightGBM (tuned, quarterly refit)",
          "negbin_glm_refit": "Neg. binomial GLM (quarterly refit)"}  # fmt: skip

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": TEXT, "figure.dpi": 100, "savefig.dpi": 200,
    "lines.linewidth": 2.0, "axes.axisbelow": True,
})  # fmt: skip


def save_figure(fig: Figure, path: Path, source: str) -> Path:
    fig.text(0.01, 0.005, source, color=TEXT2, fontsize=7.5, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def monthly_trips(monthly: pd.DataFrame, path: Path, source: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(monthly["month"], monthly["trips"] / 1e6, color=SERIES[0], marker="o", ms=4)
    ax.set_title("Completed HVFHV trips per month, development period")
    ax.set_ylabel("Trips (millions)")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=60)
    return save_figure(fig, path, source)


def hour_of_week_profile(prof: pd.DataFrame, path: Path, source: str, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    for i, b in enumerate(order):
        part = prof[prof["borough"] == b].sort_values("how")
        ax.plot(part["how"], 100 * part["share_of_week"], color=SERIES[i], lw=1.6, label=b)
    ax.set_xticks(np.arange(0, 169, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    ax.set_xlim(0, 167)
    ax.set_ylabel("% of the borough's weekly trips")
    ax.set_title(title)
    ax.legend(ncol=5, loc="upper left", fontsize=9)
    return save_figure(fig, path, source)


def zone_volume(zones: pd.DataFrame, path: Path, source: str) -> Path:
    z = zones.sort_values("mean_trips_per_hour", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    vals = z["mean_trips_per_hour"].clip(lower=1e-3)
    ax.bar(z.index, vals, width=0.8, color=SERIES[0], linewidth=0)
    ax.set_yscale("log")
    for thr, lab in ((1, "1 trip/h"), (10, "10"), (50, "50")):
        ax.axhline(thr, color=TEXT2, lw=0.8, ls="--")
        ax.text(len(z) - 1, thr * 1.08, lab, color=TEXT2, fontsize=8, ha="right")
    ax.set_xlabel("Taxi zones, ranked by mean hourly completed trips")
    ax.set_ylabel("Mean trips per hour (log)")
    ax.set_title("Mean hourly completed trips per zone, ranked")
    ax.set_xlim(-1, len(z))
    return save_figure(fig, path, source)


def acf_plot(acf_city: pd.DataFrame, path: Path, source: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.vlines(acf_city["lag"], 0, acf_city["acf"], color=SERIES[0], lw=1.0)
    for lag, lab in ((24, "1 day"), (168, "1 week")):
        ax.annotate(lab, (lag, acf_city["acf"].iloc[lag]), xytext=(4, 6),
                    textcoords="offset points", color=TEXT, fontsize=9)  # fmt: skip
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Citywide hourly trips: autocorrelation up to two weeks")
    ax.set_xlim(0, acf_city["lag"].max())
    return save_figure(fig, path, source)


def wape_by_model_horizon(tab: pd.DataFrame, models: list[str], path: Path, source: str,
                          title: str) -> Path:  # fmt: skip
    horizons = sorted(tab["horizon"].unique())
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(horizons)
    x = np.arange(len(models))
    for i, h in enumerate(horizons):
        part = tab[tab["horizon"] == h].set_index("model").reindex(models)
        ax.bar(x + (i - (len(horizons) - 1) / 2) * width, 100 * part["wape"], width * 0.9,
               color=SERIES[i], label=f"{h} h ahead", linewidth=0)  # fmt: skip
    ax.set_xticks(x, [LABELS.get(m, m) for m in models], rotation=15, ha="right")
    ax.set_ylabel("WAPE (%)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return save_figure(fig, path, source)


def ratio_vs_reference(comps: pd.DataFrame, models: list[str], reference: str, path: Path,
                       source: str, title: str) -> Path:  # fmt: skip
    c = comps[(comps["reference"] == reference) & (comps["horizon"] != "all")].copy()
    c["horizon"] = c["horizon"].astype(int)
    horizons = sorted(c["horizon"].unique())
    models = [m for m in models if m != reference and m in set(c["model"])]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(models) + 1.6))
    y = np.arange(len(models))
    for i, h in enumerate(horizons):
        part = c[c["horizon"] == h].set_index("model").reindex(models)
        yy = y + (i - (len(horizons) - 1) / 2) * 0.22
        ax.errorbar(part["ratio"], yy, xerr=[part["ratio"] - part["ci_low"], part["ci_high"] - part["ratio"]],
                    fmt="o", ms=6, color=SERIES[i], ecolor=SERIES[i], elinewidth=1.5, capsize=0,
                    label=f"{h} h ahead")  # fmt: skip
    ax.axvline(1, color=TEXT2, lw=1)
    ax.set_yticks(y, [LABELS.get(m, m) for m in models])
    ax.invert_yaxis()
    ax.set_xlabel(f"Sum of absolute errors relative to {LABELS.get(reference, reference)} "
                  "(< 1 is better; bars = 95% block-bootstrap interval)")  # fmt: skip
    ax.set_title(title)
    ax.legend(loc="lower right")
    return save_figure(fig, path, source)


def weekly_wape(week: pd.DataFrame, models: list[str], path: Path, source: str,
                events: list[tuple[str, str]], title: str) -> Path:  # fmt: skip
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(models):
        part = week[week["model"] == m].sort_values("week")
        x = pd.to_datetime(part["week"])
        ax.plot(x, 100 * part["wape"], color=SERIES[i], lw=1.8, label=LABELS.get(m, m))
    top = ax.get_ylim()[1]
    ax.set_ylim(top=top * 1.12)  # headroom for the event labels
    for k, (day, lab) in enumerate(events):
        xe = float(date2num(pd.Timestamp(day)))  # type: ignore[no-untyped-call]
        ax.axvline(xe, color=TEXT2, lw=0.8, ls="--")
        # stagger labels on two rows so neighbouring events do not collide
        ax.text(xe, top * (1.10 if k % 2 == 0 else 1.04), f" {lab.replace('_', ' ')}",
                color=TEXT2, fontsize=8, va="top")  # fmt: skip
    ax.set_ylabel("WAPE (%), all horizons")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9, ncol=4)
    return save_figure(fig, path, source)


def borough_heatmap(
    tab: pd.DataFrame, models: list[str], path: Path, source: str, title: str
) -> Path:
    # EWR has almost no HVFHV pickups, so its WAPE (ratio to near-zero actuals) swamps the colour
    # scale; it is reported in results.md instead.
    order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    boroughs = [b for b in order if b in set(tab["borough_name"])]
    m = tab.pivot(index="model", columns="borough_name", values="wape").reindex(
        index=models, columns=boroughs
    )
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(models) + 1.6))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    vals = 100 * m.to_numpy(float)
    finite = vals[np.isfinite(vals)]
    vmax = float(
        np.nanpercentile(finite, 95)
    )  # the worst 5% saturate instead of washing out the rest
    ax.imshow(np.clip(vals, None, vmax), cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(vals):
        dark = bool(np.isfinite(v) and min(v, vmax) / vmax > 0.6)
        ax.text(j, i, "n/a" if not np.isfinite(v) else f"{v:.1f}", ha="center", va="center",
                fontsize=8.5, color="white" if dark else TEXT)  # fmt: skip
    ax.set_xticks(range(len(boroughs)), boroughs)
    ax.set_yticks(range(len(models)), [LABELS.get(x, x) for x in models])
    ax.grid(False)
    ax.set_title(title)
    return save_figure(
        fig,
        path,
        source + " EWR omitted: near-zero volume makes its WAPE unstable (see results.md).",
    )


def zone_error_vs_volume(zt: pd.DataFrame, volume: pd.Series, model: str, path: Path,
                         source: str, volume_period: str, error_period: str) -> Path:  # fmt: skip
    part = zt[zt["model"] == model].set_index("zone")
    v = volume.reindex(part.index)
    keep = part["wape"].notna() & (v > 0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(
        v[keep],
        100 * part.loc[keep, "wape"],
        s=14,
        color=SERIES[0],
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Zone mean trips per hour, {volume_period} (log)")
    ax.set_ylabel(f"WAPE, {error_period}, % (log)")
    ax.set_title(f"Per-zone WAPE vs zone volume: {LABELS.get(model, model)}")
    return save_figure(fig, path, source)


def horizontal_bars(labels: list[str], values: list[float], path: Path, source: str, title: str,
                    xlabel: str) -> Path:  # fmt: skip
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.4))
    y = np.arange(len(labels))
    ax.barh(y, values, color=SERIES[0], height=0.6, linewidth=0)
    for yi, v in zip(y, values, strict=True):
        ax.text(
            v,
            float(yi),
            f" {v:.2f}" if abs(v) < 10 else f" {v:.1f}",
            va="center",
            color=TEXT,
            fontsize=8.5,
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return save_figure(fig, path, source)
