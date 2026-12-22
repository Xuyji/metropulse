"""Phase 4 uncertainty evaluation (ADR-0016).

    metropulse --profile extended phase4 --stage predict    # monthly out-of-sample point + quantile predictions
    metropulse --profile extended phase4 --stage evaluate   # every interval method, month by month
    metropulse --profile extended phase4 --stage bands      # adopted method: 80% bands, coverage per zone
    metropulse --profile extended phase4 --stage report

A method forecasting month m sees only rows whose target date is before m (ACI also learns
within m from targets already observed). Metrics are accumulated as sums per day, slice and
zone, so twelve months of nine methods never sit in memory at once.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse import external, phase1
from metropulse import probabilistic as pr
from metropulse.boosters import fit_model, predict
from metropulse.config import Settings
from metropulse.evaluation import block_bootstrap, make_fold
from metropulse.features import FEATURES
from metropulse.intervals import fix_crossing
from metropulse.ops import log, run_metadata, write_json
from metropulse.research import _research, load_frames, segments_from

SEVERE_MM = 2.5
UNUSUAL = 0.15
CANDIDATES = ["qr", "cqr", "nb", "nb_conformal", "regime", "geo", "aci", "weighted"]
SENSITIVITY = ["aci_g0.001", "aci_g0.02"]  # reported, never eligible
REPS = 2000


def work_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / "phase4"
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "phase4"
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_months(m: date, k: int) -> date:
    y, mo = divmod(m.year * 12 + m.month - 1 + k, 12)
    return date(y, mo + 1, 1)


def months(start: date, end: date) -> list[date]:
    out, m = [], start
    while m <= end:
        out.append(m)
        m = add_months(m, 1)
    return out


def usable_history(rows: pd.DataFrame, month_start: date, max_horizon: int) -> pd.DataFrame:
    """Residuals observed by the earliest forecast of the month: that forecast is issued
    `max_horizon` hours before the month starts, so later targets are not yet known (ADR-0016)."""
    cut = pd.Timestamp(month_start) - pd.Timedelta(hours=max_horizon)
    return rows[rows["target_time"] <= cut]


def _month_end(m: date) -> date:
    return add_months(m, 1) - timedelta(days=1)


def schedule(settings: Settings) -> tuple[date, date, date, date]:
    """(first point-model month, first and last evaluation month, first quantile-model month).
    The first month is the first with a full training window; evaluation is the (up to) twelve
    months ending at research.dev_end, each with at least two earlier months of residuals; the
    quantile models start one month earlier so CQR has a calibration month."""
    r = _research(settings)
    start = date.fromisoformat(settings.data.start_month + "-01") + timedelta(
        days=r.train_window_days
    )
    first = start if start.day == 1 else add_months(date(start.year, start.month, 1), 1)
    eval_end = date(r.dev_end.year, r.dev_end.month, 1)
    eval_start = max(add_months(eval_end, -11), add_months(first, 2))
    return first, eval_start, eval_end, add_months(eval_start, -1)


# ---------------------------------------------------------------- stage 1: predictions


def run_predict(settings: Settings, geo_json: dict[str, Any]) -> dict[str, int]:
    """Monthly refits of the incumbent point model, and of quantile LightGBM at every TAU."""
    r = _research(settings)
    df = phase1.dev_frame(settings, geo_json)
    inc = phase1.incumbent_params(settings)
    first, _, eval_end, qr_start = schedule(settings)
    done = 0
    for m in months(first, eval_end):
        path = work_dir(settings) / f"point_{m:%Y-%m}.parquet"
        quant = work_dir(settings) / f"quantiles_{m:%Y-%m}.parquet"
        need_q = m >= qr_start and not quant.exists()
        if path.exists() and not need_q:
            continue
        fold = make_fold(f"m_{m}", m, r, test_end=_month_end(m))
        mask = fold.masks(df["target_date"])
        fit, valid, test = df[mask["fit"]], df[mask["valid"]], df[mask["test"]]
        if not path.exists():
            mdl = fit_model(
                "lightgbm", inc, fit, valid, FEATURES, r.max_boosting_rounds, settings.seed
            )
            out = test[
                [
                    "zone",
                    "horizon",
                    "origin",
                    "target_time",
                    "target_date",
                    "target",
                    "borough_name",
                    "near_holiday",
                ]
            ].copy()
            out["pred"] = np.maximum(predict(mdl, test), 0.0)
            out["segment"] = (
                out["zone"].map(segments_from(df[mask["train"]])).fillna("under_1_per_h")
            )
            out["fit_seconds"] = mdl.fit_seconds
            out.to_parquet(path)
            log("phase4.point", month=str(m), seconds=round(mdl.fit_seconds, 1))
        if need_q:
            q = {}
            for tau in pr.TAUS:
                params = {**inc, "objective": "quantile", "alpha": tau}
                params.pop("tweedie_variance_power", None)
                mdl = fit_model(
                    "lightgbm", params, fit, valid, FEATURES, r.max_boosting_rounds, settings.seed
                )
                q[f"q{tau}"] = predict(mdl, test)
                log("phase4.quantile", month=str(m), tau=tau, seconds=round(mdl.fit_seconds, 1))
            pd.DataFrame(q, index=test.index).to_parquet(quant)
        done += 1
    return {"months_fitted": done}


# ---------------------------------------------------------------- slices and regimes


def _regimes(
    rows: pd.DataFrame, tables: dict[str, pd.DataFrame], boroughs: dict[int, str]
) -> pd.Series:
    """Regime known at the origin: near holiday, else forecast severe weather, else normal."""
    fc = (
        external.build_group("weather_fcst", rows, tables, boroughs)
        if "weather_fcst" in tables
        else None
    )
    severe = np.zeros(len(rows), bool)
    if fc is not None:
        severe = ((fc["fc_precip"] >= SEVERE_MM) | (fc["fc_snowfall"] > 0)).fillna(False).to_numpy()
    obs_days = external.observances(rows["target_time"].dt.normalize())["observance"].to_numpy() > 0
    hol = rows["near_holiday"].to_numpy(bool) | obs_days
    return pd.Series(
        np.where(hol, "holiday", np.where(severe, "severe_forecast", "normal")), index=rows.index
    )


def _eval_slices(rows: pd.DataFrame, tables: dict[str, pd.DataFrame], unusual_days: set[pd.Timestamp],
                 stress: list[tuple[str, date, date]]) -> dict[str, np.ndarray]:  # fmt: skip
    """Evaluation-only slices built from realised data (never model inputs)."""
    out: dict[str, np.ndarray] = {
        "horizon": rows["horizon"].astype(str).to_numpy(),
        "borough": rows["borough_name"].astype(str).to_numpy(),
        "segment": rows["segment"].astype(str).to_numpy(),
        "hour_period": pd.cut(rows["target_time"].dt.hour, [-1, 5, 9, 15, 19, 23],
                              labels=["night", "am_peak", "midday", "pm_peak", "evening"]).astype(str).to_numpy(),
        "regime": rows["regime"].to_numpy(),
        "near_holiday": np.where(rows["near_holiday"].to_numpy(bool), "yes", "no"),
        "unusual_demand_day": np.where(rows["target_time"].dt.normalize().isin(unusual_days), "yes", "no"),
    }  # fmt: skip
    if "weather_obs" in tables:
        w = tables["weather_obs"].drop_duplicates("hour").set_index("hour")
        p = rows["target_time"].map(w["precip"]).to_numpy(float)
        t = rows["target_time"].map(w["temp"]).to_numpy(float)
        sev = (p >= SEVERE_MM) | (
            (p > 0) & (t <= 0)
        )  # heavy rain, or precipitation at or below freezing
        out["observed_severe_weather"] = np.where(sev, "yes", "no")
    tag = np.full(len(rows), "none", dtype=object)
    for name, s, e in stress:
        tag[rows["target_date"].between(s, e).to_numpy()] = name
    out["stress_period"] = tag.astype(str)
    return out


def unusual_demand_days(panel: pd.DataFrame) -> set[pd.Timestamp]:
    """Days whose citywide trips differ by more than 15% from the median of the same weekday over
    the previous four weeks."""
    daily = panel.groupby(panel["hour"].dt.normalize())["trips"].sum()
    ref = pd.concat([daily.shift(7 * k) for k in range(1, 5)], axis=1).median(axis=1)
    ratio = daily / ref
    return set(ratio[(ratio - 1).abs() > UNUSUAL].index)


# ---------------------------------------------------------------- stage 2: evaluation


def _accumulate(acc: dict[str, list[pd.DataFrame]], method: str, rows: pd.DataFrame, s: pd.DataFrame,
                slices: dict[str, np.ndarray]) -> None:  # fmt: skip
    s = s.assign(day=rows["target_time"].dt.normalize().to_numpy(), zone=rows["zone"].to_numpy())
    metric_cols = [c for c in s.columns if c not in ("day", "zone")]
    acc["daily"].append(
        s.groupby("day")[["wis", "abs_err_median"]]
        .sum()
        .assign(n=s.groupby("day").size())
        .reset_index()
        .assign(method=method)
    )
    acc["zone"].append(
        s.groupby("zone")
        .agg(n=("cov_80", "size"), cov_80=("cov_80", "sum"))
        .reset_index()
        .assign(method=method)
    )
    for name, values in {"all": np.full(len(s), "all"), **slices}.items():
        g = s[metric_cols].groupby(values).sum().assign(n=s.groupby(values).size())
        acc["slices"].append(g.reset_index(names="value").assign(slice=name, method=method))


def _load_points(settings: Settings, zones: pd.DataFrame, tables: dict[str, pd.DataFrame],
                 wanted: list[date]) -> dict[date, pd.DataFrame]:  # fmt: skip
    boroughs = dict(zip(zones["LocationID"].astype(int), zones["Borough"].astype(str), strict=True))
    point = {m: pd.read_parquet(work_dir(settings) / f"point_{m:%Y-%m}.parquet") for m in wanted}
    for p in point.values():
        p["regime"] = _regimes(p, tables, boroughs)
        p["borough"] = p["borough_name"]
    return point


def run_evaluate(settings: Settings) -> dict[str, Any]:
    run_info = run_metadata(settings)
    panel, zones = load_frames(settings)
    tables = external.load_tables(settings)
    unusual = unusual_demand_days(panel)
    stress = [(p.name, p.start, p.end) for p in settings.stress_periods]
    first, eval_start, eval_end, qr_start = schedule(settings)
    point = _load_points(settings, zones, tables, months(first, eval_end))
    acis = {"aci": pr.ACI(0.005), "aci_g0.001": pr.ACI(0.001), "aci_g0.02": pr.ACI(0.02)}
    acc: dict[str, list[pd.DataFrame]] = {"daily": [], "zone": [], "slices": []}
    pit_bins = np.zeros(10)
    max_h = max(_research(settings).horizons)
    for m in months(eval_start, eval_end):
        hist = usable_history(
            pd.concat([p for k, p in point.items() if k < m], ignore_index=True), m, max_h
        )
        test = point[m].reset_index(drop=True)
        y = test["target"].to_numpy(float)
        slices = _eval_slices(test, tables, unusual, stress)
        qs: dict[str, np.ndarray] = {"static": pr.static(hist, test)}
        for name in ("nb", "nb_conformal", "regime", "geo", "weighted"):
            qs[name] = pr.METHODS[name](hist, test)
        for name, aci in acis.items():
            qs[name] = aci(hist, test)
        qpath = work_dir(settings) / f"quantiles_{m:%Y-%m}.parquet"
        prev = (
            work_dir(settings) / f"quantiles_{add_months(m, -1):%Y-%m}.parquet"
            if m > qr_start
            else None
        )
        if qpath.exists():
            qr = np.maximum(fix_crossing(pd.read_parquet(qpath).to_numpy(float)), 0.0)
            qs["qr"] = qr
            if prev is not None and prev.exists():
                cal_rows = point[add_months(m, -1)]
                cal_q = np.maximum(fix_crossing(pd.read_parquet(prev).to_numpy(float)), 0.0)
                qs["cqr"] = pr.cqr_from_quantiles(cal_q, cal_rows["target"].to_numpy(float), qr)
        for name, q in qs.items():
            _accumulate(acc, name, test, pr.scores(y, q), slices)
        alpha = pr.dispersion_by(hist)
        a = test["segment"].map(alpha).fillna(max(alpha.values())).to_numpy(float)
        u = pr.randomized_pit(
            y,
            np.maximum(test["pred"].to_numpy(float), 1e-6),
            a,
            np.random.default_rng(settings.seed),
        )
        pit_bins += np.histogram(u, bins=10, range=(0, 1))[0]
        log("phase4.month", month=str(m), methods=len(qs))

    out = out_dir(settings)
    daily = (
        pd.concat(acc["daily"], ignore_index=True).groupby(["method", "day"]).sum().reset_index()
    )
    sl = (
        pd.concat(acc["slices"], ignore_index=True)
        .groupby(["method", "slice", "value"])
        .sum()
        .reset_index()
    )
    zone = pd.concat(acc["zone"], ignore_index=True).groupby(["method", "zone"]).sum().reset_index()
    table = summary_table(sl)
    table.to_csv(out / "slice_metrics.csv", index=False)
    zcov = (zone.assign(c=zone["cov_80"] / zone["n"]).groupby("method")["c"]
            .apply(lambda c: float(((c < 0.75) | (c > 0.85)).mean())).rename("zones_outside_75_85"))  # fmt: skip
    comps = compare_wis(daily, settings.seed)
    overall = (
        table[table["slice"] == "all"]
        .set_index("method")
        .join(zcov)
        .join(comps.set_index("method"))
    )
    overall.to_csv(out / "overall.csv")
    decision, winner = decide(table, comps)
    pd.Series(pit_bins / pit_bins.sum(), name="share").to_csv(out / "nb_pit_histogram.csv")
    summary = {"winner": winner, "decisions": decision, "rule": RULE, "family_size": len(CANDIDATES),
               "evaluation_months": [str(m) for m in months(eval_start, eval_end)],
               "run": run_info, "test_period_used": False}  # fmt: skip
    write_json(out / "phase4_summary.json", summary)
    log("phase4.evaluate", winner=winner)
    return summary


def summary_table(sl: pd.DataFrame) -> pd.DataFrame:
    """Means per (method, slice, value) from accumulated sums, with calibration error."""
    t = sl.copy()
    for c in [c for c in t.columns if c not in ("method", "slice", "value", "n")]:
        t[c] = t[c] / t["n"]
    t["calibration_error"] = np.mean(
        [np.abs(t[f"cov_{int(lvl * 100)}"] - lvl) for lvl in pr.LEVELS], axis=0
    )
    return t


def compare_wis(daily: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Mean-WIS ratio of each method to `static`, with a Bonferroni-simultaneous block-bootstrap
    interval over days (7-day blocks)."""
    piv = daily.pivot(index="day", columns="method", values="wis").sort_index()
    alpha = 0.05 / len(CANDIDATES)
    reps = max(REPS, math.ceil(20 / (alpha / 2)))
    draws = block_bootstrap([np.arange(len(piv))], 7, reps, seed)
    base = piv["static"].to_numpy()
    rows = []
    for m in piv.columns:
        if m == "static" or piv[m].isna().any():
            continue
        v = piv[m].to_numpy()
        ratios = np.array([v[i].sum() / base[i].sum() for i in draws])
        lo, hi = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
        rows.append(
            {
                "method": m,
                "wis_ratio": float(v.sum() / base.sum()),
                "fw_ci_low": float(lo),
                "fw_ci_high": float(hi),
            }
        )
    return pd.DataFrame(rows)


RULE = ("ADR-0016: simultaneous interval for the mean-WIS ratio vs static entirely below 1; 80% coverage within "
        "2 points of nominal overall and near holidays; no regime slice more than 5 points worse than static")  # fmt: skip


def decide(table: pd.DataFrame, comps: pd.DataFrame) -> tuple[list[dict[str, Any]], str]:
    """ADR-0016's selection rule, applied mechanically."""

    def cov(method: str, slice_: str, value: str) -> float:
        r = table[
            (table["method"] == method) & (table["slice"] == slice_) & (table["value"] == value)
        ]
        return float(r["cov_80"].iloc[0]) if len(r) else float("nan")

    regime_slices = [("regime", v) for v in table.loc[table["slice"] == "regime", "value"].unique()]
    regime_slices += [(s, "yes") for s in ("observed_severe_weather", "unusual_demand_day")
                      if ((table["slice"] == s) & (table["value"] == "yes")).any()]  # fmt: skip
    ci: dict[str, float] = dict(
        zip(comps.get("method", []), comps.get("fw_ci_high", []), strict=True)
    )
    out: list[dict[str, Any]] = []
    for m in CANDIDATES:
        if m not in ci:
            out.append({"method": m, "passes": False, "reason": "not evaluated"})
            continue
        better = float(ci[m]) < 1
        calibrated = (
            abs(cov(m, "all", "all") - 0.8) <= 0.02
            and abs(cov(m, "near_holiday", "yes") - 0.8) <= 0.02
        )
        no_worse = all(not (cov(m, s, v) < cov("static", s, v) - 0.05) for s, v in regime_slices)
        wis = float(table[(table["method"] == m) & (table["slice"] == "all")]["wis"].iloc[0])
        out.append({"method": m, "passes": bool(better and calibrated and no_worse), "wis": wis,
                    "wis_better": bool(better), "calibrated": bool(calibrated), "regimes_no_worse": bool(no_worse)})  # fmt: skip
    passing = sorted((float(d["wis"]), str(d["method"])) for d in out if d["passes"])
    return out, (passing[0][1] if passing else "static")


def adopted_method(settings: Settings) -> str:
    """The interval method the holdout must use. Refuses until the Phase 4 decision exists."""
    path = out_dir(settings) / "phase4_summary.json"
    if not path.exists():
        raise RuntimeError(
            f"{path} missing: the holdout waits for the Phase 4 decision (ADR-0013 amendment 5)"
        )
    return str(json.loads(path.read_text("utf-8"))["winner"])


def run_bands(settings: Settings) -> pd.DataFrame:
    """The adopted method's 80% bands on the evaluation months, and how often each zone's
    outcomes fell inside them. The pooled coverage hides zones that are far off (the airports)."""
    method = adopted_method(settings)
    if method not in pr.METHODS:
        raise RuntimeError(f"no band stage for interval method {method!r}")
    _, zones = load_frames(settings)
    first, eval_start, eval_end, _ = schedule(settings)
    point = _load_points(settings, zones, external.load_tables(settings), months(first, eval_end))
    max_h = max(_research(settings).horizons)
    lo, hi = pr.PAIRS[0.8]
    parts = []
    for m in months(eval_start, eval_end):
        hist = usable_history(
            pd.concat([p for k, p in point.items() if k < m], ignore_index=True), m, max_h
        )
        test = point[m].reset_index(drop=True)
        q = pr.METHODS[method](hist, test)
        parts.append(
            test[["zone", "horizon", "target_time", "target", "pred"]].assign(
                lo=q[:, lo], hi=q[:, hi]
            )
        )
        log("phase4.bands", month=str(m))
    bands = pd.concat(parts, ignore_index=True)
    bands[bands["horizon"] == 1].to_parquet(work_dir(settings) / "bands_1h.parquet", index=False)
    bands["inside"] = bands["target"].between(bands["lo"], bands["hi"])
    zone = bands.groupby("zone").agg(
        mean_trips=("target", "mean"), rows=("inside", "size"), cov_80=("inside", "mean")
    )
    zone["cov_80_1h"] = bands[bands["horizon"] == 1].groupby("zone")["inside"].mean()
    zone.to_csv(out_dir(settings) / "zone_coverage.csv")
    return zone


# ---------------------------------------------------------------- the single holdout (ADR-0013 amendment 5)

RESIDUAL_METHODS = {"static", "nb", "nb_conformal", "regime", "geo", "weighted", "aci"}


def check_holdout_method(method: str) -> None:
    """Quantile-regression winners would need seven quantile models refitted through 2026;
    that path is not built, so the holdout refuses before its start marker instead of
    silently scoring a different method."""
    if method not in RESIDUAL_METHODS:
        raise RuntimeError(
            f"interval method {method!r} needs quantile models in the holdout; not implemented"
        )


def _interval_rows(settings: Settings, rows: pd.DataFrame) -> pd.DataFrame:
    _, zones = load_frames(settings)
    boroughs = dict(zip(zones["LocationID"].astype(int), zones["Borough"].astype(str), strict=True))
    r = rows.copy()
    r["origin"] = r["target_time"] - pd.to_timedelta(r["horizon"], unit="h")
    if "near_holiday" not in r:
        from metropulse.experiments import _near_holiday

        r["near_holiday"] = _near_holiday(pd.to_datetime(r["target_date"]).dt.date).to_numpy()
    r["regime"] = _regimes(r, external.load_tables(settings), boroughs)
    r["borough"] = r["borough_name"].astype(str)
    return r


def holdout_calibration(settings: Settings, geo_json: dict[str, Any], recipe: str, groups: list[str],
                        cadence: str) -> pd.DataFrame:  # fmt: skip
    """The frozen model's own out-of-sample predictions over the development evaluation months,
    retrained on the adopted cadence from the first evaluation month, as it will be through the
    holdout. (A model refitted monthly has smaller errors than a static one ageing for ten
    months; intervals calibrated on it would under-cover.) Development data only."""
    from metropulse import phase2

    r = _research(settings)
    _, eval_start, _, _ = schedule(settings)
    df = phase1.dev_frame(settings, geo_json)
    df = df[df["target_date"] >= eval_start - timedelta(days=r.train_window_days)].reset_index(
        drop=True
    )
    if groups:
        df = external.add_external(
            df, external.load_tables(settings), phase2.boroughs(settings), groups
        )
    extra = tuple(c for g in groups for c in external.GROUPS[g])
    res = phase1.cadence_predictions(
        settings, df, recipe, eval_start, r.dev_end, {}, extra, cadences=(cadence,)
    )
    rows = res["rows"][
        ["zone", "horizon", "target_time", "target_date", "target", "borough_name"]
    ].copy()
    rows["pred"] = np.maximum(res[cadence], 0.0)
    train = df[make_fold("cal", eval_start, r).masks(df["target_date"])["train"]]
    rows["segment"] = rows["zone"].map(segments_from(train)).fillna("under_1_per_h")
    log("phase4.holdout_calibration", cadence=cadence, rows=len(rows))
    return _interval_rows(settings, rows.reset_index(drop=True))


def holdout_intervals(
    settings: Settings, method: str, calib: pd.DataFrame, test: pd.DataFrame, adaptive: bool = True
) -> np.ndarray:
    """Quantiles for the holdout rows, month by month: each month's intervals use the
    development calibration rows plus only the holdout months already observed. With
    adaptive=False they use the development calibration rows only (ADR-0021 frozen calibration)."""
    check_holdout_method(method)
    t = _interval_rows(settings, test).reset_index(drop=True)
    aci = pr.ACI(0.005) if method == "aci" else None
    month = pd.to_datetime(t["target_date"]).dt.to_period("M")
    out = np.empty((len(t), len(pr.TAUS)))
    for m in sorted(month.unique()):
        start = m.to_timestamp().date()
        hist = usable_history(
            pd.concat([calib, t], ignore_index=True) if adaptive else calib,
            start,
            max(_research(settings).horizons),
        )
        part = (month == m).to_numpy()
        rows = t[part].reset_index(drop=True)
        out[part] = aci(hist, rows) if aci is not None else pr.METHODS[method](hist, rows)
    return out
