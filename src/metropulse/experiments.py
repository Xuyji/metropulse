"""Development-period experiments: low-volume zones and interval calibration (ADR-0012).

Every experiment here drops all hours after `research.dev_end` from the panel *before* building
features, so 2025 cannot leak into any result. Model choices are made on these 2024 results
only. The decision rules are fixed in code (ADOPT_RULE), before the experiments are run.

Point forecasts (the three model-selection folds, 2024-08/10/12):
- reference: tuned LightGBM (Tweedie), the cached cross-validation predictions;
- lgb_poisson: the same configuration with a Poisson objective (count-based loss);
- lgb_spatial: plus spatial pooling, the mean of the k nearest zones' recent volume at the origin;
- low_volume_specialist: a separate model trained only on zones under 10 trips/h;
- middle_out: hierarchical top-down for small zones, borough total x the zone's 28-day share;
- shrink_half: an equal blend of the reference and middle_out for small zones;
- negbin_glm: the count GLM from the same cross-validation run.

Intervals (13 monthly rolling folds, Dec 2023 to Dec 2024, tuned LightGBM refit each month; the
first two months only provide calibration history, so Feb-Dec 2024 are evaluated): four ways to
turn past residuals into an 80% band, each calibrated only on months before the one it covers.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from metropulse.config import Settings
from metropulse.evaluation import compare, dev_folds, make_fold
from metropulse.features import FEATURES, VOLUME_SEGMENTS, us_federal_holidays, wide
from metropulse.ops import log, run_metadata, write_json
from metropulse.research import (
    _lgb_params,
    _research,
    cache_dir,
    fit_lgb,
    load_frames,
    prepare,
    segments_from,
)

SMALL = ("under_1_per_h", "1_10_per_h")  # "low-volume" zones: mean < 10 trips/h in training
K_NEIGHBORS = 6
SPATIAL = ["nb_y_origin", "nb_y_roll24", "nb_y_roll168"]
SHARE_HOURS = 28 * 24
ADOPT_RULE = ("adopt a point-forecast variant only if its simultaneous (Bonferroni) interval for "
              "low-volume MAE ratio vs the reference is entirely below 1 and its all-zone interval "
              "is not entirely above 1; adopt an interval method only if it reduces the mean "
              "interval score and moves holiday coverage closer to 80% without moving overall "
              "coverage further from 80%")  # fmt: skip
NOMINAL = 0.8


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def dev_frames(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel restricted to the development period: later hours do not exist for these experiments."""
    r = _research(settings)
    panel, zones = load_frames(settings)
    cut = pd.Timestamp(r.dev_end + timedelta(days=1))
    return panel[panel["hour"] < cut].reset_index(drop=True), zones


# ---------------------------------------------------------------- spatial and hierarchical inputs


def zone_centroids(geojson: dict[str, Any]) -> pd.DataFrame:
    """Mean vertex of each zone polygon, in km on a local equirectangular projection."""
    rows = []
    for feat in geojson["features"]:
        coords: list[list[float]] = []
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            coords += poly[0]
        lon, lat = np.mean(np.array(coords), axis=0)
        rows.append({"zone": int(feat["properties"]["LocationID"]), "lon": lon, "lat": lat})
    c = pd.DataFrame(rows).groupby("zone").mean()
    c["x_km"] = c["lon"] * 111.32 * math.cos(math.radians(40.7))
    c["y_km"] = c["lat"] * 110.57
    return c


def neighbor_matrix(centroids: pd.DataFrame, zones: list[int], k: int = K_NEIGHBORS) -> np.ndarray:
    """Row-normalized k-nearest-neighbour weights over `zones` (a zone is not its own neighbour)."""
    xy = centroids.reindex(zones)[["x_km", "y_km"]].to_numpy()
    known = ~np.isnan(xy).any(axis=1)
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    d[~known, :] = np.inf
    d[:, ~known] = np.inf
    np.fill_diagonal(d, np.inf)
    w: np.ndarray = np.zeros(d.shape)
    k = min(k, int(known.sum()) - 1)  # never more neighbours than other located zones
    for i in np.flatnonzero(known):
        w[i, np.argsort(d[i])[:k]] = 1.0 / k
    return w


def spatial_features(panel: pd.DataFrame, w: np.ndarray, zones: list[int]) -> pd.DataFrame:
    """Neighbour means at the origin hour (missing neighbours ignored), long by (origin, zone)."""
    y = wide(panel, "trips").reindex(columns=zones).astype("float64")
    nb = (w > 0).astype(float)  # neighbour indicator; the mean is over neighbours with data
    out = {}
    for name, mat in (("nb_y_origin", y), ("nb_y_roll24", y.rolling(24, min_periods=1).mean()),
                      ("nb_y_roll168", y.rolling(168, min_periods=1).mean())):  # fmt: skip
        v = mat.to_numpy()
        total = np.nan_to_num(v) @ nb.T
        count = (~np.isnan(v)).astype(float) @ nb.T
        out[name] = pd.DataFrame(np.where(count > 0, total / np.maximum(count, 1.0), np.nan),
                                 index=y.index, columns=zones)  # fmt: skip
    long = pd.concat({k: v.stack(future_stack=True) for k, v in out.items()}, axis=1)
    long.index.names = ["origin", "zone"]
    return long.reset_index()


def zone_shares(panel: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Each zone's share of its borough's trips over the 28 days up to the origin hour."""
    y = wide(panel, "trips")
    roll = y.rolling(SHARE_HOURS, min_periods=24).sum()
    borough = zones.set_index("LocationID")["Borough"].reindex(roll.columns).fillna("Unknown")
    totals = roll.T.groupby(borough.to_numpy()).transform("sum").T
    share = (roll / totals.where(totals > 0)).stack(future_stack=True)
    return pd.DataFrame({"share": share}).reset_index().rename(columns={"hour": "origin"})


# ---------------------------------------------------------------- point-forecast experiments


def _poisson_mad(mu: np.ndarray) -> np.ndarray:
    """E|Y - mu| for Y ~ Poisson(mu): 2 e^-mu mu^(floor(mu)+1) / floor(mu)! (0 when mu = 0)."""
    m = np.maximum(mu, 1e-12)
    fl = np.floor(m)
    log_v = math.log(2) - m + (fl + 1) * np.log(m) - special.gammaln(fl + 1)
    return np.where(mu > 0, np.exp(log_v), 0.0)


def run_point_experiments(settings: Settings, geojson: dict[str, Any]) -> dict[str, Any]:
    r = _research(settings)
    panel, zones = dev_frames(settings)
    df = prepare(panel, zones, settings)
    zone_ids = sorted(int(z) for z in panel["zone"].unique())
    w = neighbor_matrix(zone_centroids(geojson), zone_ids)
    df = df.merge(spatial_features(panel, w, zone_ids), on=["origin", "zone"], how="left")
    df = df.merge(zone_shares(panel, zones), on=["origin", "zone"], how="left")
    params = _lgb_params(settings)["lgb_tuned"]
    cached = pd.read_parquet(cache_dir(settings) / "cv_predictions.parquet",
                             columns=["fold", "zone", "horizon", "target_time", "lgb_tuned", "negbin_glm"])  # fmt: skip
    preds = []
    for fold in dev_folds(r, "selection"):
        m = fold.masks(df["target_date"])
        train, test = df[m["train"]], df[m["test"]].copy()
        fit, valid = train[m["fit"][m["train"]]], train[m["valid"][m["train"]]]
        test["fold"] = fold.name
        seg = segments_from(train)
        test["segment"] = test["zone"].map(seg).fillna("under_1_per_h")
        for name, p, feats, rows in (
            ("lgb_poisson", {**params, "objective": "poisson"}, FEATURES, None),
            ("lgb_spatial", params, [*FEATURES, *SPATIAL], None),
            ("low_volume_specialist", params, FEATURES, set(seg[seg.isin(SMALL)].index)),
        ):
            f_, v_ = (
                (fit, valid)
                if rows is None
                else (fit[fit["zone"].isin(rows)], valid[valid["zone"].isin(rows)])
            )
            booster, rounds = fit_lgb(f_, v_, p, feats, r.max_boosting_rounds, settings.seed)
            target = test if rows is None else test[test["zone"].isin(rows)]
            test[name] = np.nan
            test.loc[target.index, name] = np.maximum(
                booster.predict(target[feats], num_iteration=rounds), 0.0
            )
            log("experiment.fit", fold=fold.name, variant=name, rounds=rounds, rows=len(f_))
        preds.append(test)
    pred = pd.concat(preds, ignore_index=True).merge(
        cached, on=["fold", "zone", "horizon", "target_time"], how="left", validate="1:1"
    )
    if pred["lgb_tuned"].isna().any():
        raise ValueError("cached CV predictions do not cover every experiment row")
    small = pred["segment"].isin(SMALL)
    pred["low_volume_specialist"] = pred["low_volume_specialist"].where(small, pred["lgb_tuned"])
    borough_total = pred.groupby(["fold", "target_time", "horizon", "borough_name"])[
        "lgb_tuned"
    ].transform("sum")
    mo = (pred["share"] * borough_total).where(pred["share"].notna(), pred["lgb_tuned"])
    pred["middle_out"] = mo.where(small, pred["lgb_tuned"])
    pred["shrink_half"] = (0.5 * pred["lgb_tuned"] + 0.5 * pred["middle_out"]).where(
        small, pred["lgb_tuned"]
    )
    return evaluate_point(pred, settings)


VARIANTS = [
    "lgb_poisson",
    "lgb_spatial",
    "low_volume_specialist",
    "middle_out",
    "shrink_half",
    "negbin_glm",
]


def evaluate_point(pred: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    r = _research(settings)
    models = ["lgb_tuned", *VARIANTS]
    rows = []
    for seg, part in [("all zones", pred), ("low-volume (< 10 trips/h)", pred[pred["segment"].isin(SMALL)]),
                      *[(s, pred[pred["segment"] == s]) for _, _, s in VOLUME_SEGMENTS]]:  # fmt: skip
        y = part["target"].to_numpy(float)
        floor = _poisson_mad(part["lgb_tuned"].to_numpy(float)).mean()
        for mdl in models:
            e = part[mdl].to_numpy(float) - y
            rows.append({"slice": seg, "model": mdl, "rows": len(part), "mae": float(np.abs(e).mean()),
                         "wape": float(np.abs(e).sum() / y.sum()) if y.sum() > 0 else float("nan"),
                         "bias": float(e.mean()), "poisson_noise_mae_floor": float(floor)})  # fmt: skip
    table = pd.DataFrame(rows)
    family = 2 * len(VARIANTS)
    alpha = 0.05 / family
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    comps = []
    for seg, part in (
        ("all zones", pred),
        ("low-volume (< 10 trips/h)", pred[pred["segment"].isin(SMALL)]),
    ):
        for mdl in VARIANTS:
            c = compare(part, mdl, "lgb_tuned", r.bootstrap_block_days, reps, settings.seed, alpha)
            comps.append({"slice": seg, "model": mdl, "reference": "lgb_tuned", **c})
    comps_df = pd.DataFrame(comps)
    adopted = []
    for mdl in VARIANTS:
        lo_v = comps_df[
            (comps_df["model"] == mdl) & (comps_df["slice"].str.startswith("low"))
        ].iloc[0]
        all_v = comps_df[(comps_df["model"] == mdl) & (comps_df["slice"] == "all zones")].iloc[0]
        if lo_v["fw_ci_high"] < 1 and not all_v["fw_ci_low"] > 1:
            adopted.append(mdl)
    return {"table": table, "comparisons": comps_df, "adopted": adopted, "family_size": family}


# ---------------------------------------------------------------- interval calibration experiment


def _near_holiday(d: pd.Series) -> pd.Series:
    years = range(int(d.min().year), int(d.max().year) + 1)
    days = {
        h + timedelta(days=k) for y in years for h in us_federal_holidays(y) for k in (-1, 0, 1)
    }
    return d.isin(days)


def monthly_origins(settings: Settings, first: date) -> list[date]:
    r = _research(settings)
    out, m = [], date(first.year, first.month, 1)
    while m <= r.dev_end:
        out.append(m)
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return out


def interval_residuals(settings: Settings) -> pd.DataFrame:
    """Monthly rolling folds over the development period: tuned LightGBM refit at the start of
    each month (364-day window, early stopping), tested on that month."""
    r = _research(settings)
    panel, zones = dev_frames(settings)
    df = prepare(panel, zones, settings)
    first = (panel["hour"].min() + pd.Timedelta(days=r.train_window_days)).date()
    params = _lgb_params(settings)["lgb_tuned"]
    out = []
    origins = monthly_origins(settings, first)
    for i, origin in enumerate(origins):
        end = (origins[i + 1] - timedelta(days=1)) if i + 1 < len(origins) else r.dev_end
        fold = make_fold(f"month_{origin.isoformat()}", origin, r, test_end=end)
        m = fold.masks(df["target_date"])
        train = df[m["train"]]
        booster, rounds = fit_lgb(train[m["fit"][m["train"]]], train[m["valid"][m["train"]]], params,
                                  FEATURES, r.max_boosting_rounds, settings.seed)  # fmt: skip
        test = df[m["test"]][["zone", "horizon", "target_time", "target_date", "target"]].copy()
        test["pred"] = np.maximum(
            booster.predict(df.loc[test.index, FEATURES], num_iteration=rounds), 0.0
        )
        test["segment"] = test["zone"].map(segments_from(train)).fillna("under_1_per_h")
        test["month"] = origin.isoformat()[:7]
        out.append(test)
        log("experiment.interval_fold", month=test["month"].iloc[0], rows=len(test), rounds=rounds)
    res = pd.concat(out, ignore_index=True)
    res["near_holiday"] = _near_holiday(pd.to_datetime(res["target_date"]).dt.date)
    res["resid"] = res["target"] - res["pred"]
    return res


INTERVAL_METHODS = ["static", "holiday_aware", "recent_month", "poisson_scaled"]


def _band(cal: pd.DataFrame, test: pd.DataFrame, method: str) -> tuple[np.ndarray, np.ndarray]:
    lo_q, hi_q = (1 - NOMINAL) / 2, 1 - (1 - NOMINAL) / 2
    keys = ["horizon", "segment"]
    if method == "poisson_scaled":
        z = pd.Series(cal["resid"].to_numpy() / np.sqrt(np.maximum(cal["pred"].to_numpy(), 1.0)))
        h = cal["horizon"].to_numpy()
        s = np.sqrt(np.maximum(test["pred"].to_numpy(), 1.0))
        ql = test["horizon"].map(z.groupby(h).quantile(lo_q)).to_numpy(float)
        qh = test["horizon"].map(z.groupby(h).quantile(hi_q)).to_numpy(float)
        return np.maximum(test["pred"].to_numpy() + ql * s, 0), test["pred"].to_numpy() + qh * s
    if method == "recent_month":
        cal = cal[cal["month"] == cal["month"].max()]
    grouped = cal.groupby(keys)["resid"]
    idx = pd.MultiIndex.from_frame(test[keys])
    ql = grouped.quantile(lo_q).reindex(idx).to_numpy(float)
    qh = grouped.quantile(hi_q).reindex(idx).to_numpy(float)
    if method == "holiday_aware":
        hol, norm = cal[cal["near_holiday"]], cal[~cal["near_holiday"]]
        k = 1.0
        if len(hol) > 1000:  # widen only; needs enough earlier holiday residuals
            h_r, n_r = hol["resid"].to_numpy(float), norm["resid"].to_numpy(float)
            spread_h = np.quantile(h_r, hi_q) - np.quantile(h_r, lo_q)
            spread_n = np.quantile(n_r, hi_q) - np.quantile(n_r, lo_q)
            k = max(1.0, float(spread_h / spread_n))
        scale = np.where(test["near_holiday"].to_numpy(), k, 1.0)
        ql, qh = ql * scale, qh * scale
    return np.maximum(test["pred"].to_numpy() + ql, 0), test["pred"].to_numpy() + qh


def evaluate_intervals(res: pd.DataFrame, min_history_months: int = 2) -> pd.DataFrame:
    months = sorted(res["month"].unique())
    rows = []
    alpha = 1 - NOMINAL
    for i, month in enumerate(months):
        if i < min_history_months:
            continue
        cal, test = res[res["month"].isin(months[:i])], res[res["month"] == month]
        y = test["target"].to_numpy(float)
        for method in INTERVAL_METHODS:
            lo, hi = _band(cal, test, method)
            covered = (y >= lo) & (y <= hi)
            score = (
                (hi - lo)
                + (2 / alpha) * np.maximum(lo - y, 0)
                + (2 / alpha) * np.maximum(y - hi, 0)
            )
            frame = pd.DataFrame({"covered": covered, "width": hi - lo, "score": score,
                                  "near_holiday": test["near_holiday"].to_numpy(),
                                  "segment": test["segment"].to_numpy()})  # fmt: skip
            for slice_, part in [("all", frame), ("near holiday", frame[frame["near_holiday"]]),
                                 ("normal days", frame[~frame["near_holiday"]]),
                                 *[(s, frame[frame["segment"] == s]) for _, _, s in VOLUME_SEGMENTS]]:  # fmt: skip
                if len(part):
                    rows.append({"month": month, "method": method, "slice": slice_, "rows": len(part),
                                 "covered": int(part["covered"].sum()), "width_sum": float(part["width"].sum()),
                                 "score_sum": float(part["score"].sum())})  # fmt: skip
    return pd.DataFrame(rows)


def summarize_intervals(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby(["method", "slice"])[["rows", "covered", "width_sum", "score_sum"]].sum()
    return pd.DataFrame({"rows": g["rows"], "coverage": g["covered"] / g["rows"],
                         "mean_width": g["width_sum"] / g["rows"],
                         "mean_interval_score": g["score_sum"] / g["rows"]}).reset_index()  # fmt: skip


def choose_interval_method(summary: pd.DataFrame) -> str:
    """Apply ADOPT_RULE: the lowest interval score among methods that beat `static` on score,
    bring holiday coverage closer to nominal, and keep overall coverage at least as close."""
    stat = {(str(m), str(sl)): (c, sc) for m, sl, c, sc in zip(
        summary["method"], summary["slice"], summary["coverage"].astype(float).tolist(),
        summary["mean_interval_score"].astype(float).tolist(), strict=True)}  # fmt: skip

    def cov_gap(m: str, sl: str) -> float:
        return abs(stat[(m, sl)][0] - NOMINAL)

    def score(m: str) -> float:
        return stat[(m, "all")][1]

    ok = [m for m in INTERVAL_METHODS[1:]
          if score(m) < score("static") and cov_gap(m, "near holiday") < cov_gap("static", "near holiday")
          and cov_gap(m, "all") <= cov_gap("static", "all") + 1e-9]  # fmt: skip
    return min(ok, key=score) if ok else "static"


# ---------------------------------------------------------------- orchestration


def run_experiments(
    settings: Settings, geojson: dict[str, Any], kinds: tuple[str, ...] = ("point", "intervals")
) -> dict[str, Any]:
    run_info = run_metadata(settings)
    out = out_dir(settings)
    summary: dict[str, Any] = {"run": run_info, "rule": ADOPT_RULE, "test_period_used": False,
                               "data_until": str(_research(settings).dev_end)}  # fmt: skip
    if "point" in kinds:
        point = run_point_experiments(settings, geojson)
        point["table"].to_csv(out / "low_volume_point.csv", index=False)
        point["comparisons"].to_csv(out / "low_volume_comparisons.csv", index=False)
        summary["point"] = {"adopted": point["adopted"], "family_size": point["family_size"]}
    if "intervals" in kinds:
        res = interval_residuals(settings)
        ev = evaluate_intervals(res)
        ev.to_csv(out / "interval_calibration_monthly.csv", index=False)
        summ = summarize_intervals(ev)
        summ.to_csv(out / "interval_calibration_summary.csv", index=False)
        summary["intervals"] = {
            "chosen": choose_interval_method(summ),
            "months_evaluated": sorted(ev["month"].unique().tolist()),
        }
    prior = (
        json.loads((out / "summary.json").read_text("utf-8"))
        if (out / "summary.json").exists()
        else {}
    )
    write_json(out / "summary.json", {**prior, **summary})
    return summary
