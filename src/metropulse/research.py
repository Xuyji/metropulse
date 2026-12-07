"""Forecasting study: tuning, rolling-origin model comparison, ablation, final 2025 evaluation.

Design (config `research:` and docs/research_report.md):
- Development data ends at `dev_end`. Hyperparameters are searched on the *tuning* folds only;
  models are compared on the disjoint *selection* folds; the final period is scored once.
- Every model is direct multi-horizon: horizon is an input (LightGBM) or one fit per horizon
  (count GLMs); nothing is fed back recursively.
- All models are scored on exactly the same rows. Baselines with no value (after a missing or
  DST hour) fall back to the 7-day mean; the fallback share is reported.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from metropulse.baselines import (
    CountGLM,
    fit_count_glm,
    hist_median_4wk,
    seasonal_naive,
    with_fallback,
)
from metropulse.config import ResearchConfig, Settings
from metropulse.contracts import check
from metropulse.evaluation import (
    Fold,
    compare,
    dev_folds,
    final_folds,
    mase_by_zone,
    metrics_table,
    seasonal_scale,
)
from metropulse.features import (
    CATEGORICAL,
    FEATURES,
    VOLUME_SEGMENTS,
    WEEK,
    build_features,
    wide,
)
from metropulse.reliability import hour_period, stress_label

BASELINES = ["seasonal_naive", "hist_median_4wk"]
GLMS = ["poisson_glm", "negbin_glm"]
LGBS = ["lgb_default", "lgb_tuned"]
MODELS = [*BASELINES, *GLMS, *LGBS]
KEYS = ["fold", "zone", "horizon", "target_time", "target_date", "target", "borough_name",
        "service_zone", "hour_period", "stress", "segment"]  # fmt: skip

ABLATION_GROUPS: dict[str, list[str]] = {
    "recent_lags": ["y_origin", "y_origin_lag1"],
    "rolling_means": ["y_roll24", "y_roll168", "missing_share24"],
    "seasonal_lags": ["y_same_hour_last_week", "y_same_hour_4wk_mean"],
    "calendar": ["target_hour", "target_dow", "target_holiday"],
    "zone_identity": ["zone", "borough"],
    "city_and_wait_context": ["city_origin", "wait_p50_origin"],
}

LGB_DEFAULT: dict[str, Any] = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 31,
                               "min_data_in_leaf": 20}  # fmt: skip
SEARCH_SPACE: dict[str, list[Any]] = {
    "objective": ["regression", "poisson", "tweedie"],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [31, 63, 127, 255],
    "min_data_in_leaf": [50, 200, 1000],
    "feature_fraction": [0.7, 0.9, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    "tweedie_variance_power": [1.2, 1.35, 1.5],
}

Tracker = Callable[[str, dict[str, Any], dict[str, float]], None]


def _no_track(run_name: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
    return None


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "research"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / "research"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _research(settings: Settings) -> ResearchConfig:
    if settings.research is None:
        raise ValueError(f"profile {settings.profile!r} has no `research:` section")
    return settings.research


def load_frames(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    gold = settings.paths.data_dir / "gold" / settings.profile
    return pd.read_parquet(check("panel", gold / "panel.parquet")), pd.read_parquet(
        check("zones", gold / "zones.parquet")
    )


def prepare(panel: pd.DataFrame, zones: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Feature rows with a known target, plus slicing columns."""
    r = _research(settings)
    df = build_features(panel, zones, r.horizons)
    df = df[df["target"].notna()].reset_index(drop=True)  # missing target hours are not zeros
    zinfo = zones.set_index("LocationID")
    df["borough_name"] = df["zone"].map(zinfo["Borough"]).fillna("Unknown")
    df["service_zone"] = df["zone"].map(zinfo["service_zone"]).fillna("unknown")
    df["hour_period"] = hour_period(df["target_hour"])
    df["stress"] = stress_label(df["target_time"], settings)
    return df


def segments_from(train: pd.DataFrame) -> pd.Series:
    """Zone volume segment from mean trips/hour in this fold's training window only."""
    mean = train.groupby("zone")["target"].mean()
    labels = pd.Series("under_1_per_h", index=mean.index)
    for lo, hi, name in VOLUME_SEGMENTS:
        labels[(mean >= lo) & (mean < hi)] = name
    return labels


def fit_lgb(
    fit: pd.DataFrame, valid: pd.DataFrame, params: dict[str, Any], features: list[str],
    max_rounds: int, seed: int,
) -> tuple[lgb.Booster, int]:  # fmt: skip
    cats = [c for c in CATEGORICAL if c in features]
    full = {**params, "metric": "l1", "verbosity": -1, "seed": seed, "deterministic": True,
            "force_row_wise": True}  # fmt: skip
    train_set = lgb.Dataset(fit[features], fit["target"], categorical_feature=cats)
    valid_set = lgb.Dataset(valid[features], valid["target"], reference=train_set)
    booster = lgb.train(full, train_set, num_boost_round=max_rounds, valid_sets=[valid_set],
                        callbacks=[lgb.early_stopping(50, verbose=False)])  # fmt: skip
    return booster, int(booster.best_iteration or max_rounds)


def run_fold(
    fold: Fold, df: pd.DataFrame, settings: Settings, lgb_params: dict[str, dict[str, Any]],
    glm_families: list[str], features: list[str] = FEATURES,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Fit every requested model on the fold's training window; predict its test rows."""
    r = _research(settings)
    m = fold.masks(df["target_date"])
    train, test = df[m["train"]], df[m["test"]].copy()
    if len(train) == 0 or len(test) == 0:
        raise ValueError(f"{fold.name}: empty training or test rows")
    test["fold"] = fold.name
    test["segment"] = test["zone"].map(segments_from(train)).fillna("under_1_per_h")
    timings: list[dict[str, Any]] = []
    fallback = {}
    for name, fn in (("seasonal_naive", seasonal_naive), ("hist_median_4wk", hist_median_4wk)):
        raw = fn(test)
        fallback[name] = float(np.isnan(raw).mean())
        test[name] = with_fallback(raw, test)
    extras: dict[str, Any] = {"fallback_share": fallback, "glm": {}, "lgb": {}}
    for fam in glm_families:
        name = f"{fam}_glm"
        test[name] = np.nan
        t0, fit_s = time.perf_counter(), 0.0
        for h in r.horizons:
            tr, te = train[train["horizon"] == h], test["horizon"] == h
            s = time.perf_counter()
            model: CountGLM = fit_count_glm(tr, fam)
            fit_s += time.perf_counter() - s
            test.loc[te, name] = model.predict(test[te])
            test.loc[te, f"{name}_logscore"] = model.log_score(
                test.loc[te, "target"].to_numpy(float), test.loc[te, name].to_numpy(float)
            )
            extras["glm"][f"{name}_h{h}"] = {"alpha": model.alpha, "params": model.params.tolist()}
        timings.append({"fold": fold.name, "model": name, "fit_seconds": fit_s,
                        "total_seconds": time.perf_counter() - t0, "train_rows": len(train)})  # fmt: skip
    fit_rows, valid_rows = train[m["fit"][m["train"]]], train[m["valid"][m["train"]]]
    for name, params in lgb_params.items():
        s = time.perf_counter()
        booster, rounds = fit_lgb(fit_rows, valid_rows, params, features,
                                  r.max_boosting_rounds, settings.seed)  # fmt: skip
        fit_s = time.perf_counter() - s
        s = time.perf_counter()
        test[name] = np.maximum(booster.predict(test[features], num_iteration=rounds), 0.0)
        timings.append({"fold": fold.name, "model": name, "fit_seconds": fit_s,
                        "predict_seconds": time.perf_counter() - s, "rounds": rounds,
                        "train_rows": len(fit_rows)})  # fmt: skip
        extras["lgb"][name] = {"booster": booster, "rounds": rounds}
    extras["mase_scale"] = seasonal_scale(train[train["horizon"] == min(r.horizons)])
    cols = [c for c in test.columns if c in KEYS or c in lgb_params or c.endswith(("_glm", "_logscore"))
            or c in BASELINES]  # fmt: skip
    return test[cols], timings, extras


def _sample_params(rng: np.random.Generator) -> dict[str, Any]:
    p = {k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items()}
    if p["objective"] != "tweedie":
        p.pop("tweedie_variance_power")
    return p


def run_tuning(settings: Settings, df: pd.DataFrame, track: Tracker = _no_track) -> dict[str, Any]:
    """Random search on the tuning folds only. Trial 0 is the default configuration."""
    r = _research(settings)
    rng = np.random.default_rng(settings.seed)
    trials = [dict(LGB_DEFAULT)] + [_sample_params(rng) for _ in range(r.tuning_trials - 1)]
    rows = []
    for fold in dev_folds(r, "tuning"):
        m = fold.masks(df["target_date"])
        fit_rows, valid_rows, test = df[m["fit"]], df[m["valid"]], df[m["test"]]
        for i, params in enumerate(trials):
            s = time.perf_counter()
            booster, rounds = fit_lgb(fit_rows, valid_rows, params, FEATURES,
                                      r.max_boosting_rounds, settings.seed)  # fmt: skip
            pred = np.maximum(booster.predict(test[FEATURES], num_iteration=rounds), 0.0)
            mae = float(np.mean(np.abs(pred - test["target"].to_numpy(float))))
            rows.append({"trial": i, "fold": fold.name, "mae": mae, "rounds": rounds,
                         "fit_seconds": time.perf_counter() - s, "params": json.dumps(params)})  # fmt: skip
            track(f"tune_trial{i}_{fold.name}", params, {"mae": mae, "rounds": float(rounds)})
    table = pd.DataFrame(rows)
    summary = table.groupby("trial").agg(mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                                         mean_rounds=("rounds", "mean"), params=("params", "first"))  # fmt: skip
    best = int(summary["mean_mae"].idxmin())
    out = out_dir(settings)
    table.to_csv(out / "tuning_trials.csv", index=False)
    summary.reset_index().to_csv(out / "tuning_summary.csv", index=False)
    result = {"best_trial": best, "best_params": trials[best], "default_params": LGB_DEFAULT,
              "folds": [f.name for f in dev_folds(r, "tuning")]}  # fmt: skip
    (out / "best_params.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _lgb_params(settings: Settings) -> dict[str, dict[str, Any]]:
    path = out_dir(settings) / "best_params.json"
    if not path.exists():
        raise FileNotFoundError("run the `tune` stage first (best_params.json missing)")
    best = json.loads(path.read_text("utf-8"))
    return {"lgb_default": best["default_params"], "lgb_tuned": best["best_params"]}


def evaluate_predictions(pred: pd.DataFrame, models: list[str], scales: dict[str, pd.Series],
                         settings: Settings, prefix: str) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Metric tables (overall, by horizon / borough / segment / zone / hour period / stress),
    MASE, bottom-up hierarchy, and bootstrap comparisons vs every baseline."""
    t: dict[str, pd.DataFrame] = {}
    for name, by in {"overall": None, "horizon": ["horizon"], "borough": ["borough_name"],
                     "segment": ["segment"], "hour_period": ["hour_period"], "stress": ["stress"],
                     "zone": ["zone"], "fold": ["fold"], "fold_horizon": ["fold", "horizon"]}.items():  # fmt: skip
        t[name] = metrics_table(pred, models, by)
    mase_rows = []
    for (fold, h), part in pred.groupby(["fold", "horizon"]):
        for mdl in models:
            z = mase_by_zone(part, mdl, scales[str(fold)])
            mase_rows.append({"fold": fold, "horizon": h, "model": mdl, "zones_defined": int(z.notna().sum()),
                              "zones_undefined": int(z.isna().sum()), "mase_median": float(z.median()),
                              "mase_mean": float(z.mean())})  # fmt: skip
    t["mase"] = pd.DataFrame(mase_rows)
    levels = []
    for level, by in (("borough", ["borough_name"]), ("city", [])):
        agg = (
            pred.groupby(["fold", "target_time", "horizon", *by])[["target", *models]]
            .sum()
            .reset_index()
        )
        tab = metrics_table(agg, models, ["horizon"])
        tab.insert(0, "level", level)
        levels.append(tab)
    zone_level = t["horizon"].copy()
    zone_level.insert(0, "level", "zone")
    t["hierarchy"] = pd.concat([zone_level, *levels], ignore_index=True)
    t["comparisons"] = comparison_table(pred, models, settings)
    logs = [c for c in pred.columns if c.endswith("_logscore")]
    if logs:
        t["log_score"] = pred.groupby("horizon")[logs].mean().reset_index()
    out = out_dir(settings)
    for name, tab in t.items():
        tab.to_csv(out / f"{prefix}_{name}.csv", index=False)
    return t


def comparison_table(pred: pd.DataFrame, models: list[str], settings: Settings) -> pd.DataFrame:
    """Bootstrap comparisons vs every baseline and the pre-specified head-to-heads, for all
    horizons pooled and per horizon. The pooled rows are the headline family: they also get a
    Bonferroni simultaneous interval over that family. Per-horizon rows are marginal 95% only."""
    r = _research(settings)
    pairs = [(m, ref) for ref in BASELINES for m in models if m != ref]
    if "lgb_tuned" in models:
        pairs += [
            ("lgb_tuned", ref)
            for ref in ("negbin_glm", "poisson_glm", "lgb_default")
            if ref in models
        ]
    pairs += [
        (m, ref)
        for m, ref in (("lgb_tuned_refit", "lgb_tuned"), ("negbin_glm_refit", "negbin_glm"))
        if m in models and ref in models
    ]  # distribution-shift question: refit vs frozen
    fam = 0.05 / len(pairs)
    fam_reps = max(r.bootstrap_reps, math.ceil(20 / (fam / 2)))  # >= 20 resamples in each tail
    rows = []
    for h in [None, *r.horizons]:
        part = pred if h is None else pred[pred["horizon"] == h]
        for mdl, ref in pairs:
            if h is None:
                c = compare(part, mdl, ref, r.bootstrap_block_days, fam_reps, settings.seed, fam)
            else:
                c = compare(part, mdl, ref, r.bootstrap_block_days, r.bootstrap_reps, settings.seed)
            rows.append({"horizon": "all" if h is None else h, "model": mdl, "reference": ref, **c})
    return pd.DataFrame(rows)


def recompare(settings: Settings) -> None:
    """Rewrite cv_/final_comparisons.csv from the cached predictions of earlier cv/final runs."""
    out = out_dir(settings)
    for prefix, extra in (("cv", []), ("final", ["lgb_tuned_refit", "negbin_glm_refit"])):
        path = cache_dir(settings) / f"{prefix}_predictions.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run the {prefix} stage first")
        pred = pd.read_parquet(path)
        comparison_table(pred, [*MODELS, *extra], settings).to_csv(
            out / f"{prefix}_comparisons.csv", index=False
        )


def persistence_check(settings: Settings) -> pd.DataFrame:
    """Is "the last observed hour" a stronger baseline than seasonal naive? Scored on the final
    test targets straight from the panel (independent of the feature code), same missing-hour
    rule: targets that are not `ok` are dropped; a missing predictor counts as 0."""
    r = _research(settings)
    panel, _ = load_frames(settings)
    y = wide(panel, "trips")
    start = pd.Timestamp(r.dev_end + timedelta(days=1))
    in_test = (y.index >= start) & (y.index < pd.Timestamp(r.final_end + timedelta(days=1)))
    target = y[in_test].stack(future_stack=True).to_numpy(float)
    keep = ~np.isnan(target)
    rows = []
    for h in r.horizons:
        for name, lag in (("persistence", h), ("seasonal_naive", WEEK)):
            pred = y.shift(lag)[in_test].stack(future_stack=True).to_numpy(float)
            err = np.nan_to_num(pred[keep], nan=0.0) - target[keep]
            rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "n": int(keep.sum()),
                    "mae": float(np.abs(err).mean()),
                }
            )
    return pd.DataFrame(rows)


def run_cv(
    settings: Settings, df: pd.DataFrame, track: Tracker = _no_track
) -> dict[str, pd.DataFrame]:
    r = _research(settings)
    lgb_params = _lgb_params(settings)
    preds, timings, scales = [], [], {}
    for fold in dev_folds(r, "selection"):
        pred, tim, extra = run_fold(fold, df, settings, lgb_params, ["poisson", "negbin"])
        preds.append(pred)
        timings += tim
        scales[fold.name] = extra["mase_scale"]
        for mdl in MODELS:
            mae = float(np.mean(np.abs(pred[mdl] - pred["target"])))
            track(f"cv_{mdl}_{fold.name}", lgb_params.get(mdl, {"model": mdl}), {"mae": mae})
        (out_dir(settings) / f"cv_fallback_{fold.name}.json").write_text(
            json.dumps(extra["fallback_share"]), encoding="utf-8"
        )
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(cache_dir(settings) / "cv_predictions.parquet")
    pd.DataFrame(timings).to_csv(out_dir(settings) / "cv_timings.csv", index=False)
    return evaluate_predictions(pred, MODELS, scales, settings, "cv")


def run_ablation(settings: Settings, df: pd.DataFrame, track: Tracker = _no_track) -> pd.DataFrame:
    """Retrain the tuned LightGBM without each feature group on the ablation folds."""
    r = _research(settings)
    params = _lgb_params(settings)["lgb_tuned"]
    rows = []
    for fold in dev_folds(r, "ablation"):
        m = fold.masks(df["target_date"])
        fit_rows, valid_rows, test = df[m["fit"]], df[m["valid"]], df[m["test"]]
        y = test["target"].to_numpy(float)
        for group, cols in {"none (full model)": [], **ABLATION_GROUPS}.items():
            feats = [f for f in FEATURES if f not in cols]
            booster, rounds = fit_lgb(fit_rows, valid_rows, params, feats,
                                      r.max_boosting_rounds, settings.seed)  # fmt: skip
            pred = np.maximum(booster.predict(test[feats], num_iteration=rounds), 0.0)
            mae = float(np.mean(np.abs(pred - y)))
            wape = float(np.sum(np.abs(pred - y)) / np.sum(y))
            rows.append(
                {"fold": fold.name, "dropped": group, "mae": mae, "wape": wape, "rounds": rounds}
            )
            track(f"ablation_{group}_{fold.name}", {"dropped": group}, {"mae": mae, "wape": wape})
    tab = pd.DataFrame(rows)
    full = tab[tab["dropped"] == "none (full model)"].set_index("fold")["mae"]
    tab["mae_change_pct"] = 100 * (tab["mae"] / tab["fold"].map(full) - 1)
    tab.to_csv(out_dir(settings) / "ablation.csv", index=False)
    return tab


def run_final(settings: Settings, df: pd.DataFrame, track: Tracker = _no_track) -> dict[str, Any]:
    """The single look at the final test period: static models frozen at dev_end, plus a
    quarterly-refit LightGBM and NB GLM to study behaviour under distribution shift."""
    r = _research(settings)
    lgb_params = _lgb_params(settings)
    plan = final_folds(r)
    static, timings, extra = run_fold(
        plan["static"][0], df, settings, lgb_params, ["poisson", "negbin"]
    )
    refits = []
    for fold in plan["refit"]:
        p, tim, _ = run_fold(fold, df, settings, {"lgb_tuned": lgb_params["lgb_tuned"]}, ["negbin"])
        refits.append(
            p[["zone", "horizon", "target_time", "lgb_tuned", "negbin_glm"]].rename(
                columns={"lgb_tuned": "lgb_tuned_refit", "negbin_glm": "negbin_glm_refit"}
            )
        )
        timings += [{**t_, "variant": "refit"} for t_ in tim]
    pred = static.merge(
        pd.concat(refits), on=["zone", "horizon", "target_time"], how="left", validate="1:1"
    )
    pred["month"] = pred["target_time"].dt.strftime("%Y-%m")
    pred["week"] = pred["target_time"].dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    pred.to_parquet(cache_dir(settings) / "final_predictions.parquet")
    pd.DataFrame(timings).to_csv(out_dir(settings) / "final_timings.csv", index=False)
    models = [*MODELS, "lgb_tuned_refit", "negbin_glm_refit"]
    tables = evaluate_predictions(pred, models, {pred["fold"].iloc[0]: extra["mase_scale"]},
                                  settings, "final")  # fmt: skip
    for name, by in {"month": ["month"], "week": ["week"]}.items():
        metrics_table(pred, models, by).to_csv(out_dir(settings) / f"final_{name}.csv", index=False)
    booster: lgb.Booster = extra["lgb"]["lgb_tuned"]["booster"]
    # `static` keeps the feature frame's index (the merge above does not).
    X = df.loc[
        static.sample(min(r.shap_sample, len(static)), random_state=settings.seed).index, FEATURES
    ]
    contrib = np.asarray(
        booster.predict(X, pred_contrib=True, num_iteration=extra["lgb"]["lgb_tuned"]["rounds"])
    )
    shap = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib[:, :-1]).mean(axis=0),
                         "gain": booster.feature_importance("gain")}).sort_values(
        "mean_abs_shap", ascending=False)  # fmt: skip
    shap["gain_share"] = shap["gain"] / shap["gain"].sum()
    shap.to_csv(out_dir(settings) / "final_shap.csv", index=False)
    overall = tables["overall"].set_index("model")
    for mdl in models:
        track(
            f"final_{mdl}",
            lgb_params.get(mdl.replace("_refit", ""), {"model": mdl}),
            {
                k: float(overall[k].to_dict()[mdl])
                for k in ("mae", "rmse", "wape", "poisson_deviance")
            },
        )
    return {"tables": tables, "shap": shap}
