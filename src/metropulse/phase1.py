"""Phase 1 advanced forecasting (ADR-0013): stages run in order, each writing its own outputs.

    metropulse --profile extended phase1 --stage features   # dev feature frame (+ graph features)
    metropulse --profile extended phase1 --stage hpo --family lightgbm|xgboost|catboost
    metropulse --profile extended phase1 --stage select     # 2025 folds: every candidate
    metropulse --profile extended phase1 --stage drift      # 2025: retraining cadence
    metropulse --profile extended phase1 --stage holdout    # 2026-01..10, scored once

Development stages see only data up to research.dev_end (2025-12-31): the panel is cut before
features are built. The holdout stage refuses to run twice (a marker file records the first run).
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.baselines import design, nb2_alpha
from metropulse.boosters import (
    FAMILIES,
    Fitted,
    fit_model,
    latency_ms,
    model_bytes,
    predict,
    suggest,
)
from metropulse.config import Settings
from metropulse.evaluation import Fold, compare, dev_folds, make_fold
from metropulse.experiments import SMALL, _near_holiday, neighbor_matrix, zone_centroids
from metropulse.features import FEATURES, VOLUME_SEGMENTS, build_features
from metropulse.graph import flow_matrix, weighted_features
from metropulse.hierarchy import (
    aggregate_panel,
    projection,
    shrink_covariance,
    summing_matrix,
    wls_structural,
)
from metropulse.ops import active_seconds, log, run_metadata, write_json
from metropulse.research import _research, load_frames, prepare, segments_from

KNN = ["knn_y_origin", "knn_y_roll24"]
FLOW = ["up_y_origin", "up_y_roll24"]
HPO_SAMPLE = 0.25
HPO_TRIALS = {
    "lightgbm": 40,
    "xgboost": 30,
    "catboost": 12,
}  # catboost cut from 20: ADR-0013 amendment
SHAP_KEEP = 0.01
ADOPT_RULE = ("a candidate replaces the incumbent only if (1) its simultaneous interval for the all-zone MAE "
              "ratio lies entirely below 1, (2) neither its low-volume nor its near-holiday interval lies "
              "entirely above 1, and (3) if its fit time exceeds 3x the incumbent's, its all-zone simultaneous "
              "interval lies entirely below 0.99; among passing candidates the lowest all-zone MAE wins")  # fmt: skip
CADENCE_RULE = "a more frequent retraining cadence is adopted only if its simultaneous interval vs static lies entirely below 1"


def work_dir(settings: Settings) -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / "phase1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "actual" / settings.profile / "phase1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def incumbent_params(settings: Settings) -> dict[str, Any]:
    """The original study's tuned LightGBM (ADR-0008), read from its committed result file."""
    path = (
        settings.paths.reports_dir
        / "generated"
        / "actual"
        / "study"
        / "research"
        / "best_params.json"
    )
    return dict(json.loads(path.read_text("utf-8"))["best_params"])


# ---------------------------------------------------------------- feature frames


def feature_frame(settings: Settings, geo: dict[str, Any], until: date) -> pd.DataFrame:
    """Point-in-time features + graph features, from a panel cut at the end of `until`."""
    panel, zones = load_frames(settings)
    panel = panel[panel["hour"] < pd.Timestamp(until + timedelta(days=1))].reset_index(drop=True)
    df = prepare(panel, zones, settings)
    knn = neighbor_matrix(zone_centroids(geo), list(range(1, 264)))
    up = flow_matrix(settings.paths.data_dir / "bronze")
    for w, prefix in ((knn, "knn"), (up, "up")):
        df = df.merge(weighted_features(panel, w, prefix), on=["origin", "zone"], how="left")
    df["near_holiday"] = _near_holiday(pd.to_datetime(df["target_date"]).dt.date).to_numpy()
    return df


def dev_frame_key(settings: Settings, geo: dict[str, Any]) -> str:
    """What the development frame depends on: the code that builds it, the panel and zone files,
    the source-file manifest (flow weights), the zone geometry and the research config."""
    import hashlib
    import inspect

    from metropulse import experiments, features, graph, research

    gold = settings.paths.data_dir / "gold" / settings.profile
    files = [
        gold / "panel.parquet",
        gold / "zones.parquet",
        settings.paths.data_dir / "bronze" / "_manifest.json",
    ]
    code = [inspect.getsource(m) for m in (features, graph)] + [
        inspect.getsource(fn) for fn in (research.load_frames, research.prepare, feature_frame, experiments.zone_centroids,
                                         experiments.neighbor_matrix, experiments._near_holiday)]  # fmt: skip
    parts = [*code, *(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" if p.exists() else f"{p.name}:missing" for p in files),
             json.dumps(geo, sort_keys=True), _research(settings).model_dump_json()]  # fmt: skip
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def dev_frame(settings: Settings, geo: dict[str, Any]) -> pd.DataFrame:
    """The cached development feature frame, rebuilt when anything it depends on changes
    (Phase 10 audit: an unkeyed cache would silently keep stale features)."""
    path = work_dir(settings) / "dev_features.parquet"
    key_path = path.with_suffix(".key")
    key = dev_frame_key(settings, geo)
    if path.exists() and key_path.exists() and key_path.read_text("utf-8") == key:
        return pd.read_parquet(path)
    df = feature_frame(settings, geo, _research(settings).dev_end)
    df.to_parquet(path)
    key_path.write_text(key, encoding="utf-8")  # last: the frame is complete
    return df


# ---------------------------------------------------------------- Optuna search


def run_hpo(
    settings: Settings, df: pd.DataFrame, family: str, n_trials: int | None = None
) -> dict[str, Any]:
    import optuna

    r = _research(settings)
    n_trials = n_trials or HPO_TRIALS[family]
    folds = []
    for k, fold in enumerate(dev_folds(r, "tuning")):
        m = fold.masks(df["target_date"])
        fit = df[m["fit"]]
        keep = np.random.default_rng(settings.seed + k).random(len(fit)) < HPO_SAMPLE
        folds.append((fold.name, fit[keep], df[m["valid"]], df[m["test"]]))
    storage = f"sqlite:///{(work_dir(settings) / 'optuna.db').as_posix()}"
    study = optuna.create_study(study_name=f"{settings.profile}-{family}", storage=storage, load_if_exists=True,
                                direction="minimize", sampler=optuna.samplers.TPESampler(seed=settings.seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5))  # fmt: skip

    def objective(trial: Any) -> float:
        params = suggest(family, trial)
        maes = []
        for step, (name, fit, valid, test) in enumerate(folds):
            m = fit_model(
                family, params, fit, valid, FEATURES, r.max_boosting_rounds, settings.seed
            )
            mae = float(np.mean(np.abs(predict(m, test) - test["target"].to_numpy(float))))
            maes.append(mae)
            trial.set_user_attr(f"rounds_{name}", m.rounds)
            trial.set_user_attr(f"fit_seconds_{name}", m.fit_seconds)
            trial.report(mae, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(maes))

    done = len([t for t in study.trials if t.state.is_finished()])
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done)
    trials = study.trials_dataframe()
    trials.to_csv(out_dir(settings) / f"hpo_{family}_trials.csv", index=False)
    best = study.best_trial
    result = {"family": family, "best_value_mae": best.value, "best_trial": best.number,
              "best_params": suggest(family, optuna.trial.FixedTrial(best.params)),
              "trials_finished": len(trials), "pruned": int((trials["state"] == "PRUNED").sum()),
              "sample_fraction": HPO_SAMPLE, "folds": [f[0] for f in folds], "run": run_metadata(settings)}  # fmt: skip
    write_json(out_dir(settings) / f"hpo_{family}.json", result)
    log("phase1.hpo", family=family, best=best.value, trials=len(trials))
    return result


def tuned_params(settings: Settings, family: str) -> dict[str, Any]:
    return dict(
        json.loads((out_dir(settings) / f"hpo_{family}.json").read_text("utf-8"))["best_params"]
    )


# ---------------------------------------------------------------- candidate models on one fold

GROUPS = {"geographic": ["zone", "borough"],
          "calendar": ["horizon", "target_hour", "target_dow", "target_holiday"],
          "seasonal": ["y_same_hour_last_week", "y_same_hour_4wk_mean", "y_roll168"],
          "recent demand": ["y_origin", "y_origin_lag1", "y_roll24", "missing_share24", "city_origin", "wait_p50_origin"]}  # fmt: skip


def _interactions(m: Fitted, rows: pd.DataFrame, seed: int, n: int = 20_000) -> dict[str, Any]:
    """Mean |SHAP interaction| between feature groups (XGBoost TreeSHAP), off-diagonal only."""
    import xgboost as xgb

    from metropulse.boosters import _cats

    sample = rows.sample(min(n, len(rows)), random_state=seed)
    try:
        inter = np.asarray(m.model.predict(xgb.DMatrix(_cats(sample, m.features), enable_categorical=True),
                                           pred_interactions=True, iteration_range=(0, m.rounds)))  # fmt: skip
    except xgb.core.XGBoostError as e:
        return {"status": f"not available: {e}"}
    mean_abs = np.abs(inter[:, :-1, :-1]).mean(axis=0)
    idx = {f: i for i, f in enumerate(m.features)}
    names = list(GROUPS)
    mat = pd.DataFrame(0.0, index=names, columns=names)
    for a in names:
        for b in names:
            ia = [idx[f] for f in GROUPS[a] if f in idx]
            ib = [idx[f] for f in GROUPS[b] if f in idx]
            block = mean_abs[np.ix_(ia, ib)]
            if a == b:
                block = (
                    block - np.diag(np.diag(block)) if block.shape[0] == block.shape[1] else block
                )
            mat.loc[a, b] = float(block.sum())
    main = np.abs(np.diagonal(inter[:, :-1, :-1], axis1=1, axis2=2)).mean(axis=0)
    pairs = sorted(((float(mean_abs[i, j] + mean_abs[j, i]), m.features[i], m.features[j])
                    for i in range(len(m.features)) for j in range(i + 1, len(m.features))), reverse=True)[:10]  # fmt: skip
    return {"status": "ok", "rows": len(sample), "group_matrix": mat.round(4).to_dict(),
            "main_effect_total": float(main.sum()), "interaction_total": float(mean_abs.sum() - np.trace(mean_abs)),
            "top_pairs": [{"pair": f"{a} x {b}", "mean_abs": v} for v, a, b in pairs]}  # fmt: skip


def _shap_shares(m: Fitted, rows: pd.DataFrame, n: int, seed: int) -> pd.Series:
    sample = rows.sample(min(n, len(rows)), random_state=seed)
    contrib = np.asarray(
        m.model.predict(sample[m.features], pred_contrib=True, num_iteration=m.rounds)
    )
    share = np.abs(contrib[:, :-1]).mean(axis=0)
    return pd.Series(share / share.sum(), index=m.features)


def _hurdle(params: dict[str, Any], fit: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame,
            feats: list[str], r: Any, seed: int) -> tuple[np.ndarray, float]:  # fmt: skip
    """P(y > 0) from a binary LightGBM x E[y | y > 0] from a LightGBM on positive rows."""
    t0 = active_seconds()
    clf_params = {
        "objective": "binary",
        "learning_rate": 0.1,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
    }
    clf = fit_model("lightgbm", clf_params, _positive(fit), _positive(valid), feats,
                    r.max_boosting_rounds, seed)  # fmt: skip
    cnt = fit_model("lightgbm", params, fit[fit["target"] > 0], valid[valid["target"] > 0], feats,
                    r.max_boosting_rounds, seed)  # fmt: skip
    p = np.clip(predict(clf, test), 0, 1)  # binary objective: predict returns a probability
    return p * predict(cnt, test), active_seconds() - t0


def _positive(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(target=(d["target"] > 0).astype(float))


def _inflation_design(d: pd.DataFrame) -> np.ndarray:
    """Zero-inflation part of the ZIP model: intercept + log1p(7-day mean volume)."""
    return np.column_stack(
        [np.ones(len(d)), np.log1p(np.nan_to_num(d["y_roll168"].to_numpy(float)))]
    )


def _zip_glm(fit: pd.DataFrame, test: pd.DataFrame, seed: int) -> tuple[np.ndarray, float, str]:
    """Zero-inflated Poisson GLM (statsmodels) on the count-model design; fit on <= 300k rows."""
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    t0 = active_seconds()
    sample = fit.sample(min(300_000, len(fit)), random_state=seed)
    x, xt = design(sample), design(test)
    try:
        res = ZeroInflatedPoisson(
            sample["target"].to_numpy(float), x, exog_infl=_inflation_design(sample)
        ).fit(method="bfgs", maxiter=200, disp=False)
        pred = np.array(
            res.predict(xt, exog_infl=_inflation_design(test), which="mean"), dtype=np.float64
        )
        status = "converged" if res.mle_retvals.get("converged", False) else "not converged"
    except (np.linalg.LinAlgError, ValueError) as e:
        pred, status = np.full(len(test), np.nan), f"failed: {e}"
    return np.clip(np.nan_to_num(pred, nan=0.0), 0, None), active_seconds() - t0, status


def _aggregate_base(settings: Settings, panel: pd.DataFrame, zones: pd.DataFrame, level: str, fold: Fold,
                    params: dict[str, Any], r: Any) -> tuple[pd.DataFrame, pd.DataFrame, float]:  # fmt: skip
    """Incumbent-recipe LightGBM on borough or city totals: predictions on validation and test rows."""
    agg, table = aggregate_panel(panel, zones, level)
    df = build_features(agg, table, r.horizons)
    df = df[df["target"].notna()].reset_index(drop=True)
    m = fold.masks(df["target_date"])
    model = fit_model(
        "lightgbm",
        params,
        df[m["fit"]],
        df[m["valid"]],
        FEATURES,
        r.max_boosting_rounds,
        settings.seed,
    )
    valid, test = df[m["valid"]].copy(), df[m["test"]].copy()
    valid["pred"], test["pred"] = predict(model, valid), predict(model, test)
    names = dict(zip(table["LocationID"], table["Borough"], strict=True))
    for d in (valid, test):
        d["node"] = d["zone"].map(names)
    return valid, test, model.fit_seconds


def _reconcile(zone_valid: pd.DataFrame, zone_test: pd.DataFrame, agg: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
               zone_borough: pd.Series, horizon: int) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Coherent forecasts at every node for one horizon: bottom-up, WLS-structural and MinT-shrink.
    Returns test-period frames (index target_time, columns = nodes) per method, plus actuals."""
    boroughs = sorted(zone_borough.unique())
    zones_order = list(zone_borough.index)
    s = summing_matrix(zone_borough, boroughs)
    out: dict[str, pd.DataFrame] = {}
    for kind, (zf, bi) in {"valid": (zone_valid, 0), "test": (zone_test, 1)}.items():
        z_pred = (
            zf[zf["horizon"] == horizon]
            .pivot(index="target_time", columns="zone", values="pred")
            .reindex(columns=zones_order)
        )
        z_true = (
            zf[zf["horizon"] == horizon]
            .pivot(index="target_time", columns="zone", values="target")
            .reindex(columns=zones_order)
        )
        b = agg["borough"][bi]
        b = b[b["horizon"] == horizon]
        b_pred = b.pivot(index="target_time", columns="node", values="pred").reindex(
            columns=boroughs
        )
        b_true = b.pivot(index="target_time", columns="node", values="target").reindex(
            columns=boroughs
        )
        c = agg["city"][bi]
        c = c[c["horizon"] == horizon].set_index("target_time")
        idx = z_pred.index.intersection(b_pred.index).intersection(c.index)
        base = np.column_stack(
            [c.loc[idx, "pred"].to_numpy(), b_pred.loc[idx].to_numpy(), z_pred.loc[idx].to_numpy()]
        )
        true = np.column_stack(
            [
                c.loc[idx, "target"].to_numpy(),
                b_true.loc[idx].to_numpy(),
                z_true.loc[idx].to_numpy(),
            ]
        )
        out[f"{kind}_base"] = pd.DataFrame(base, index=idx)
        out[f"{kind}_true"] = pd.DataFrame(true, index=idx)
    resid = (out["valid_true"] - out["valid_base"]).to_numpy()
    w_mint, lam = shrink_covariance(resid)
    yb = out["test_base"].to_numpy().T
    nb = 1 + len(boroughs)
    bottom_up = s @ yb[nb:]
    res = {"actual": out["test_true"], "base": out["test_base"],
           "bottom_up": pd.DataFrame(bottom_up.T, index=out["test_base"].index),
           "wls_structural": pd.DataFrame((projection(s, wls_structural(s)) @ yb).T, index=out["test_base"].index),
           "mint_shrink": pd.DataFrame((projection(s, w_mint) @ yb).T, index=out["test_base"].index)}  # fmt: skip
    res["meta"] = pd.DataFrame(
        {"lambda": [lam], "nodes": [s.shape[0]], "boroughs": [len(boroughs)]}
    )
    return res


def run_fold_candidates(settings: Settings, df: pd.DataFrame, fold: Fold, panel: pd.DataFrame, zones: pd.DataFrame,
                        stack_weights: np.ndarray | None) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    r = _research(settings)
    m = fold.masks(df["target_date"])
    train, test = df[m["train"]], df[m["test"]].copy()
    fit, valid = df[m["fit"]], df[m["valid"]]
    seg = segments_from(train)
    test["segment"] = test["zone"].map(seg).fillna("under_1_per_h")
    test["fold"] = fold.name
    small_zones = set(seg[seg.isin(SMALL)].index)
    inc = incumbent_params(settings)
    batch = test[(test["horizon"] == 1)].head(263)
    costs: list[dict[str, Any]] = []
    models: dict[str, Fitted] = {}

    def run(name: str, family: str, params: dict[str, Any], feats: list[str]) -> None:
        mdl = fit_model(family, params, fit, valid, feats, r.max_boosting_rounds, settings.seed)
        test[name] = predict(mdl, test)
        models[name] = mdl
        costs.append({"fold": fold.name, "candidate": name, "fit_seconds": mdl.fit_seconds, "rounds": mdl.rounds,
                      "latency_ms_263": latency_ms(mdl, batch, 30), "model_bytes": model_bytes(mdl)})  # fmt: skip
        log(
            "phase1.fit",
            fold=fold.name,
            candidate=name,
            seconds=round(mdl.fit_seconds, 1),
            rounds=mdl.rounds,
        )

    run("lgb_incumbent", "lightgbm", inc, FEATURES)
    for family, name in (
        ("lightgbm", "lgb_optuna"),
        ("xgboost", "xgb_optuna"),
        ("catboost", "cat_optuna"),
    ):
        run(name, family, tuned_params(settings, family), FEATURES)
    run("lgb_knn", "lightgbm", inc, [*FEATURES, *KNN])
    run("lgb_flow", "lightgbm", inc, [*FEATURES, *FLOW])

    # Feature selection on this fold's validation rows only (never the test rows).
    shares = _shap_shares(models["lgb_incumbent"], valid, 50_000, settings.seed)
    kept = [f for f in FEATURES if shares[f] >= SHAP_KEEP]
    run("lgb_selected", "lightgbm", inc, kept)
    costs[-1]["fit_seconds"] += costs[0][
        "fit_seconds"
    ]  # selecting the features needs the incumbent fit

    # Low-volume models: incumbent elsewhere.
    small_fit, small_valid = (
        fit[fit["zone"].isin(small_zones)],
        valid[valid["zone"].isin(small_zones)],
    )
    small_test = test["zone"].isin(small_zones)
    hp, hsec = _hurdle(inc, small_fit, small_valid, test[small_test], FEATURES, r, settings.seed)
    test["hurdle"] = test["lgb_incumbent"]
    test.loc[small_test, "hurdle"] = hp
    zp, zsec, zstatus = _zip_glm(small_fit, test[small_test], settings.seed)
    test["zip_glm"] = test["lgb_incumbent"]
    test.loc[small_test, "zip_glm"] = zp
    costs += [{"fold": fold.name, "candidate": "hurdle", "fit_seconds": costs[0]["fit_seconds"] + hsec},
              {"fold": fold.name, "candidate": "zip_glm", "fit_seconds": costs[0]["fit_seconds"] + zsec, "status": zstatus}]  # fmt: skip

    # Ensembles of the three tuned libraries.
    trio = ["lgb_optuna", "xgb_optuna", "cat_optuna"]
    test["ens_mean"] = test[trio].mean(axis=1)
    w = stack_weights if stack_weights is not None else np.full(3, 1 / 3)
    test["ens_stack"] = test[trio].to_numpy() @ w
    trio_cost = sum(c["fit_seconds"] for c in costs if c["candidate"] in trio)
    trio_lat = sum(c["latency_ms_263"] for c in costs if c["candidate"] in trio)
    trio_bytes = sum(c["model_bytes"] for c in costs if c["candidate"] in trio)
    costs += [{"fold": fold.name, "candidate": "ens_mean", "fit_seconds": trio_cost,
               "latency_ms_263": trio_lat, "model_bytes": trio_bytes},
              {"fold": fold.name, "candidate": "ens_stack", "fit_seconds": trio_cost, "weights": w.round(4).tolist(),
               "latency_ms_263": trio_lat, "model_bytes": trio_bytes}]  # fmt: skip

    # Hierarchy: incumbent zone forecasts + borough and city base models, reconciled per horizon.
    zone_valid = valid.assign(pred=predict(models["lgb_incumbent"], valid))
    agg, agg_sec = {}, 0.0
    for level in ("borough", "city"):
        v, t_, sec = _aggregate_base(settings, panel, zones, level, fold, inc, r)
        agg[level], agg_sec = (v, t_), agg_sec + sec
    zone_ids = sorted(int(z) for z in panel["zone"].unique())
    zone_borough = zones.set_index("LocationID")["Borough"].reindex(zone_ids).fillna("Unknown")
    test["mint_zone"] = test["lgb_incumbent"]
    levels = []
    for h in r.horizons:
        rec = _reconcile(zone_valid, test.assign(pred=test["lgb_incumbent"]), agg, zone_borough, h)
        nb = 1 + int(rec["meta"]["boroughs"].iloc[0])
        mint_z = rec["mint_shrink"].iloc[:, nb:]
        mint_z.columns = zone_ids
        long = pd.DataFrame({"mint": mint_z.stack(future_stack=True)}).reset_index()
        long.columns = ["target_time", "zone", "mint"]
        key = test["horizon"] == h
        merged = test.loc[key, ["target_time", "zone"]].merge(
            long, on=["target_time", "zone"], how="left"
        )
        vals = merged["mint"].to_numpy(float)
        test.loc[key, "mint_zone"] = np.where(
            np.isnan(vals), test.loc[key, "lgb_incumbent"], np.maximum(vals, 0)
        )
        for method in ("base", "bottom_up", "wls_structural", "mint_shrink"):
            err = (rec[method] - rec["actual"]).abs()
            for lvl, cols in (
                ("city", [0]),
                ("borough", list(range(1, nb))),
                ("zone", list(range(nb, err.shape[1]))),
            ):
                levels.append({"fold": fold.name, "horizon": h, "method": method, "level": lvl,
                               "mae": float(err.iloc[:, cols].to_numpy().mean()),
                               "wape": float(err.iloc[:, cols].to_numpy().sum() / rec["actual"].iloc[:, cols].to_numpy().sum()),
                               "lambda": float(rec["meta"]["lambda"].iloc[0])})  # fmt: skip
    costs.append(
        {
            "fold": fold.name,
            "candidate": "mint_zone",
            "fit_seconds": costs[0]["fit_seconds"] + agg_sec,
        }
    )

    last = fold.name == dev_folds(r, "selection")[-1].name  # interactions once, on the latest fold
    interactions = _interactions(models["xgb_optuna"], test, settings.seed) if last else None

    # Zero-inflation diagnostic on low-volume test rows (incumbent mean as mu).
    y = test.loc[small_test, "target"].to_numpy(float)
    mu = np.maximum(test.loc[small_test, "lgb_incumbent"].to_numpy(float), 1e-9)
    alpha = nb2_alpha(
        small_fit["target"].to_numpy(float),
        np.maximum(predict(models["lgb_incumbent"], small_fit), 1e-9),
    )
    nb_p0 = (1 + alpha * mu) ** (-1 / alpha)
    extra = {"shares": shares.to_dict(), "kept": kept, "hierarchy": levels, "interactions": interactions,
             "zero_inflation": {"fold": fold.name, "rows": len(y), "observed_zero_share": float((y == 0).mean()),
                                "poisson_zero_share": float(np.exp(-mu).mean()), "nb_zero_share": float(nb_p0.mean()),
                                "nb_alpha": alpha, "zip_status": zstatus},
             "models": models}  # fmt: skip
    return test, costs, extra


# ---------------------------------------------------------------- selection stage


CANDIDATES = ["lgb_optuna", "xgb_optuna", "cat_optuna", "lgb_knn", "lgb_flow", "lgb_selected", "hurdle", "zip_glm",
              "ens_mean", "ens_stack", "mint_zone"]  # fmt: skip


def _stack_weights(preds: list[pd.DataFrame]) -> np.ndarray | None:
    """Non-negative weights summing to 1 that minimize squared error on earlier folds' predictions."""
    from scipy.optimize import nnls

    if not preds:
        return None
    p = pd.concat(preds)
    x, y = (
        p[["lgb_optuna", "xgb_optuna", "cat_optuna"]].to_numpy(float),
        p["target"].to_numpy(float),
    )
    w, _ = nnls(x, y)
    return np.asarray(w / w.sum() if w.sum() > 0 else np.full(3, 1 / 3))


def decide_candidates(
    comps: pd.DataFrame, cost: pd.DataFrame, acc: pd.DataFrame,
    candidates: list[str] | None = None, base: str = "lgb_incumbent",
) -> tuple[list[dict[str, Any]], str]:  # fmt: skip
    """ADOPT_RULE (also ADR-0014's), applied mechanically. Returns per-candidate decisions and
    the winner (`base` if none passes)."""
    inc_fit = float(cost.loc[cost["candidate"] == base, "fit_seconds"].iloc[0])
    decision = []
    for cand in CANDIDATES if candidates is None else candidates:
        cc = {str(k): {kk: float(vv) for kk, vv in v.items() if isinstance(vv, int | float)}
              for k, v in comps[comps["candidate"] == cand].set_index("slice").to_dict("index").items()}  # fmt: skip
        fit_s = float(cost.loc[cost["candidate"] == cand, "fit_seconds"].iloc[0])
        heavy = fit_s > 3 * inc_fit
        worse = [
            cc.get(s, {}).get("fw_ci_low", float("nan")) > 1
            for s in ("low-volume zones", "near holiday")
        ]  # NaN: no rows
        ok = cc["all zones"]["fw_ci_high"] < (0.99 if heavy else 1.0) and not any(worse)
        mae = float(acc[(acc["slice"] == "all zones") & (acc["candidate"] == cand)]["mae"].iloc[0])
        decision.append(
            {"candidate": cand, "passes": bool(ok), "fit_time_ratio": fit_s / inc_fit, "mae": mae}
        )
    passing = sorted((d["mae"], d["candidate"]) for d in decision if d["passes"])
    return decision, str(passing[0][1]) if passing else base


def choose_cadence(comps: list[dict[str, Any]]) -> str:
    """CADENCE_RULE: the cadence with the lowest ratio among those whose simultaneous interval
    against static lies entirely below 1; otherwise static."""
    adopted = sorted(
        (float(c["ratio"]), str(c["cadence"])) for c in comps if float(c["fw_ci_high"]) < 1
    )
    return adopted[0][1] if adopted else "static"


def plan_trigger_origins(
    start: date, end: date, recent_error: Any, validation_error: Any
) -> list[date]:
    """Weekly checks (Mondays): refit at the check when the current model's error over the 14 days
    before it exceeds TRIGGER_RATIO x its validation error, at most once per TRIGGER_COOLDOWN_DAYS.
    `recent_error(origin, t)` may only use targets observed before t; None = nothing observed."""
    origins, current = [start], start
    t = start + timedelta(days=(7 - start.weekday()) % 7 or 7)
    while t <= end:
        if (t - current).days >= TRIGGER_COOLDOWN_DAYS:
            recent = recent_error(current, t)
            if recent is not None and recent > TRIGGER_RATIO * validation_error(current):
                origins.append(t)
                current = t
        t += timedelta(days=7)
    return origins


SENSITIVITY_BLOCKS = (7, 14, 28)  # days; 28 = a whole fold, so folds are resampled as clusters


def run_block_sensitivity(settings: Settings) -> pd.DataFrame:
    """Post-result sensitivity check (Phase 10 audit finding 9), not part of the adoption rule:
    the all-zone comparisons against the incumbent with longer bootstrap blocks. Each 28-day fold
    offers only four 7-day blocks; 14-day blocks keep more dependence, and 28-day blocks resample
    whole folds (four clusters). Reads the cached selection predictions; fits nothing."""
    r = _research(settings)
    frames = [pd.read_parquet(work_dir(settings) / f"select_{f.name}.parquet")
              for f in dev_folds(r, "selection")]  # fmt: skip
    p = pd.concat(frames, ignore_index=True)
    cands = [c for c in CANDIDATES if c in p]
    alpha = 0.05 / (len(CANDIDATES) * 3)  # the selection family (ADR-0013)
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    rows = [{"block_days": b, "candidate": c,
             **compare(p, c, "lgb_incumbent", b, reps, settings.seed, alpha)}
            for b in SENSITIVITY_BLOCKS for c in cands]  # fmt: skip
    out = pd.DataFrame(rows)
    out["passes_condition_1"] = out["fw_ci_high"] < 1
    out.to_csv(out_dir(settings) / "select_block_sensitivity.csv", index=False)
    log("phase1.block_sensitivity", passing={b: out.loc[(out["block_days"] == b) & out["passes_condition_1"], "candidate"].tolist()
                                              for b in SENSITIVITY_BLOCKS})  # fmt: skip
    return out


def run_select(settings: Settings, df: pd.DataFrame, geo: dict[str, Any]) -> dict[str, Any]:
    r = _research(settings)
    run_info = run_metadata(settings)
    panel, zones = load_frames(settings)
    panel = panel[panel["hour"] < pd.Timestamp(r.dev_end + timedelta(days=1))]
    preds, costs, extras = [], [], []
    for fold in dev_folds(r, "selection"):
        cache = work_dir(settings) / f"select_{fold.name}.parquet"
        if cache.exists():  # resume after an interruption: folds already done are not refit
            p = pd.read_parquet(cache)
            c = json.loads((work_dir(settings) / f"select_{fold.name}.json").read_text("utf-8"))
            preds.append(p)
            costs += c["costs"]
            extras.append(c["extra"])
            continue
        p, c, ex = run_fold_candidates(settings, df, fold, panel, zones, _stack_weights(preds))
        keep = ["fold", "zone", "horizon", "target_time", "target_date", "target", "segment", "near_holiday",
                "borough_name", "y_same_hour_last_week", "y_same_hour_4wk_median", "y_roll168", "lgb_incumbent", *CANDIDATES]  # fmt: skip
        p = p[keep]
        p.to_parquet(cache)
        ex.pop("models")
        write_json(work_dir(settings) / f"select_{fold.name}.json", {"costs": c, "extra": ex})
        preds.append(p)
        costs += c
        extras.append(ex)
    pred = pd.concat(preds, ignore_index=True)
    return evaluate_select(settings, pred, pd.DataFrame(costs), extras, run_info)


def evaluate_select(settings: Settings, pred: pd.DataFrame, costs: pd.DataFrame, extras: list[dict[str, Any]],
                    run_info: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    r = _research(settings)
    out = out_dir(settings)
    slices = {"all zones": pred, "low-volume zones": pred[pred["segment"].isin(SMALL)],
              "near holiday": pred[pred["near_holiday"]]}  # fmt: skip
    family = len(CANDIDATES) * len(slices)
    alpha = 0.05 / family
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    rows: list[dict[str, Any]] = []
    for sname, part in slices.items():
        for cand in CANDIDATES:
            if part.empty:  # e.g. no holiday inside the folds: nothing to compare, recorded as such
                rows.append({"slice": sname, "candidate": cand, "note": "no rows"})
                continue
            c = compare(
                part, cand, "lgb_incumbent", r.bootstrap_block_days, reps, settings.seed, alpha
            )
            rows.append({"slice": sname, "candidate": cand, **c})
    comps = pd.DataFrame(rows)
    comps.to_csv(out / "select_comparisons.csv", index=False)
    acc = []
    for sname, part in slices.items():
        if part.empty:
            continue
        y = part["target"].to_numpy(float)
        for cand in ["lgb_incumbent", *CANDIDATES]:
            e = part[cand].to_numpy(float) - y
            acc.append({"slice": sname, "candidate": cand, "mae": float(np.abs(e).mean()),
                        "wape": float(np.abs(e).sum() / y.sum()), "bias": float(e.mean())})  # fmt: skip
    acc += _group_mae(pred, "fold", "fold") + _group_mae(pred, "borough_name", "borough")
    acc_df = pd.DataFrame(acc)
    acc_df.to_csv(out / "select_accuracy.csv", index=False)
    cost = costs.groupby("candidate").agg(fit_seconds=("fit_seconds", "sum")).reset_index()
    lat = costs.dropna(subset=["latency_ms_263"]) if "latency_ms_263" in costs else costs.iloc[0:0]
    if len(lat):
        cost = cost.merge(lat.groupby("candidate").agg(latency_ms_263=("latency_ms_263", "median"),
                                                       model_bytes=("model_bytes", "median")).reset_index(), how="left")  # fmt: skip
    cost.to_csv(out / "select_costs.csv", index=False)
    decision, winner = decide_candidates(comps, cost, acc_df)
    shares = pd.DataFrame(
        [e["shares"] for e in extras], index=[f"fold{i + 1}" for i in range(len(extras))]
    )
    shares.T.to_csv(out / "feature_shap_shares.csv")
    stability = feature_stability(shares)
    hier = pd.DataFrame([row for e in extras for row in e["hierarchy"]])
    hier.to_csv(out / "hierarchy_levels.csv", index=False)
    zi = pd.DataFrame([e["zero_inflation"] for e in extras])
    zi.to_csv(out / "zero_inflation.csv", index=False)
    summary = {"rule": ADOPT_RULE, "family_size": family, "winner": winner, "decisions": decision,
               "features_kept": {f"fold{i + 1}": e["kept"] for i, e in enumerate(extras)},
               "feature_stability": stability, "run": run_info, "test_period_used": False}  # fmt: skip
    write_json(out / "select_summary.json", summary)
    log("phase1.select", winner=winner)
    return summary


def _group_mae(pred: pd.DataFrame, column: str, label: str) -> list[dict[str, Any]]:
    """MAE of every model within each value of `column` (fold, borough): robustness slices."""
    rows = []
    for value in pred[column].unique():
        part = pred[pred[column] == value]
        for cand in ["lgb_incumbent", *CANDIDATES]:
            rows.append({"slice": f"{label} {value}", "candidate": cand,
                         "mae": float((part[cand] - part["target"]).abs().mean())})  # fmt: skip
    return rows


def feature_stability(shares: pd.DataFrame) -> dict[str, Any]:
    """Mean pairwise Kendall tau of feature rankings across folds, and top-5 overlap (Jaccard)."""
    from scipy.stats import kendalltau

    taus, jac = [], []
    rows = list(shares.index)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = shares.loc[rows[i]], shares.loc[rows[j]]
            taus.append(float(kendalltau(a, b).statistic))
            ta, tb = set(a.nlargest(5).index), set(b.nlargest(5).index)
            jac.append(len(ta & tb) / len(ta | tb))
    return {"mean_kendall_tau": float(np.mean(taus)) if taus else float("nan"),
            "min_kendall_tau": float(np.min(taus)) if taus else float("nan"),
            "mean_top5_jaccard": float(np.mean(jac)) if jac else float("nan")}  # fmt: skip


# ---------------------------------------------------------------- recipes, cadence, holdout

TRIGGER_RATIO = 1.15  # refit when trailing 14-day MAE exceeds the model's validation MAE by 15%
TRIGGER_COOLDOWN_DAYS = 28
CADENCE_RECIPES = (
    "lgb_incumbent",
    "lgb_optuna",
    "xgb_optuna",
    "cat_optuna",
    "lgb_knn",
    "lgb_flow",
    "ens_mean",
)


def recipe_specs(
    settings: Settings, name: str, extra: tuple[str, ...] = ()
) -> list[tuple[str, dict[str, Any], list[str]]]:
    """(family, params, features) for each model a recipe averages. Candidates that need fold-specific
    machinery (hurdle, ZIP, MinT, per-fold feature selection, stacking weights) are not cadence recipes."""
    inc = incumbent_params(settings)
    tuned = (
        {f: tuned_params(settings, f) for f in FAMILIES}
        if name not in ("lgb_incumbent", "lgb_knn", "lgb_flow")
        else {}
    )
    specs: dict[str, list[tuple[str, dict[str, Any], list[str]]]] = {
        "lgb_incumbent": [("lightgbm", inc, FEATURES)],
        "lgb_knn": [("lightgbm", inc, [*FEATURES, *KNN])],
        "lgb_flow": [("lightgbm", inc, [*FEATURES, *FLOW])],
    }
    if tuned:
        specs |= {"lgb_optuna": [("lightgbm", tuned["lightgbm"], FEATURES)],
                  "xgb_optuna": [("xgboost", tuned["xgboost"], FEATURES)],
                  "cat_optuna": [("catboost", tuned["catboost"], FEATURES)],
                  "ens_mean": [(f, tuned[f], FEATURES) for f in FAMILIES]}  # fmt: skip
    if name not in specs:
        raise ValueError(f"{name!r} is not a cadence recipe; choose one of {CADENCE_RECIPES}")
    return [(f, p, [*feats, *extra]) for f, p, feats in specs[name]]  # extra: Phase 2 columns


def fit_recipe(
    settings: Settings, name: str, df: pd.DataFrame, origin: date, extra: tuple[str, ...] = ()
) -> tuple[list[Fitted], float, float]:
    """Fit a recipe at `origin` (364-day window, last 14 days for early stopping). Returns the
    models, their total fit seconds, and the recipe's MAE on its own validation window."""
    r = _research(settings)
    m = make_fold(f"origin_{origin}", origin, r).masks(df["target_date"])
    fit, valid = df[m["fit"]], df[m["valid"]]
    models = [fit_model(f, p, fit, valid, feats, r.max_boosting_rounds, settings.seed)
              for f, p, feats in recipe_specs(settings, name, extra)]  # fmt: skip
    v_mae = float(np.mean(np.abs(predict_recipe(models, valid) - valid["target"].to_numpy(float))))
    return models, sum(x.fit_seconds for x in models), v_mae


def predict_recipe(models: list[Fitted], rows: pd.DataFrame) -> np.ndarray:
    return np.mean([predict(m, rows) for m in models], axis=0)


def _month_starts(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def cadence_predictions(settings: Settings, df: pd.DataFrame, name: str, start: date, end: date,
                        cache: dict[date, tuple[list[Fitted], float, float]],
                        extra: tuple[str, ...] = (),
                        cadences: tuple[str, ...] = ("static", "quarterly", "monthly", "triggered")) -> dict[str, Any]:  # fmt: skip
    """Predictions for targets in [start, end] under the requested retraining cadences (all four
    by default). Fits are cached by origin, so cadences that share an origin share the model."""
    period = df[(df["target_date"] >= start) & (df["target_date"] <= end)]

    def model_at(o: date) -> tuple[list[Fitted], float, float]:
        if o not in cache:
            cache[o] = fit_recipe(settings, name, df, o, extra)
            log("phase1.cadence_fit", recipe=name, origin=str(o), seconds=round(cache[o][1], 1))
        return cache[o]

    def scheduled(origins: list[date]) -> np.ndarray:
        pred = np.full(len(period), np.nan)
        bounds = [*origins[1:], end + timedelta(days=1)]
        for o, nxt in zip(origins, bounds, strict=True):
            sel = ((period["target_date"] >= o) & (period["target_date"] < nxt)).to_numpy()
            pred[sel] = predict_recipe(model_at(o)[0], period[sel])
        return pred

    months = _month_starts(start, end)
    quarters = [m for m in months if m.month in (1, 4, 7, 10)] or [start]
    plans = {"static": [start], "quarterly": quarters, "monthly": months}
    out: dict[str, Any] = {c: scheduled(o) for c, o in plans.items() if c in cadences}
    out["rows"] = period
    if "triggered" not in cadences:
        return out

    # Error-triggered (plan_trigger_origins): refit when recent error exceeds the model's own
    # validation error, using only targets observed before each weekly check.
    def recent_error(origin: date, t: date) -> float | None:
        window = (
            (period["target_date"] >= t - timedelta(days=14)) & (period["target_date"] < t)
        ).to_numpy()
        if not window.any():
            return None
        y = period.loc[window, "target"].to_numpy(float)
        return float(np.mean(np.abs(predict_recipe(model_at(origin)[0], period[window]) - y)))

    origins = plan_trigger_origins(start, end, recent_error, lambda o: model_at(o)[2])
    out["triggered"] = scheduled(origins)
    out["trigger_origins"] = [str(o) for o in origins]
    out["rows"] = period
    return out


def run_drift(settings: Settings, df: pd.DataFrame, winner: str) -> dict[str, Any]:
    from metropulse.monitoring import psi

    r = _research(settings)
    run_info = run_metadata(settings)
    name = winner if winner in CADENCE_RECIPES else "lgb_incumbent"
    first_data = pd.Timestamp(df["origin"].min()).date() + timedelta(days=r.train_window_days)
    start, end = max(date(r.dev_end.year, 1, 1), first_data), r.dev_end
    res = cadence_predictions(settings, df, name, start, end, {})
    p = res["rows"][["zone", "horizon", "target_time", "target_date", "target"]].copy()
    p["fold"] = str(r.dev_end.year)
    for c in ("static", "quarterly", "monthly", "triggered"):
        p[c] = res[c]
    alpha = 0.05 / 3
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    comps: list[dict[str, Any]] = [{"cadence": c, **compare(p, c, "static", r.bootstrap_block_days, reps, settings.seed, alpha)}
             for c in ("quarterly", "monthly", "triggered")]  # fmt: skip
    cadence = choose_cadence(comps)
    p["month"] = pd.to_datetime(p["target_date"]).dt.strftime("%Y-%m")
    monthly = p.groupby("month").apply(
        lambda g: pd.Series({c: float(np.abs(g[c] - g["target"]).mean()) for c in ("static", "quarterly", "monthly", "triggered")}),
        include_groups=False).reset_index()  # fmt: skip
    m0 = make_fold("static", start, r).masks(df["target_date"])
    train = df[m0["train"]]
    drift = []
    for month, g in df[(df["target_date"] >= start) & (df["target_date"] <= end)].groupby(
            pd.to_datetime(df["target_date"]).dt.strftime("%Y-%m")):  # fmt: skip
        for f in ("y_origin", "y_roll24", "y_roll168", "city_origin", "wait_p50_origin"):
            drift.append({"month": month, "feature": f,
                          "psi": psi(train[f].dropna().to_numpy(float), g[f].dropna().to_numpy(float))})  # fmt: skip
    out = out_dir(settings)
    pd.DataFrame(comps).to_csv(out / "drift_cadence_comparisons.csv", index=False)
    monthly.to_csv(out / "drift_monthly_mae.csv", index=False)
    pd.DataFrame(drift).to_csv(out / "drift_feature_psi.csv", index=False)
    summary = {"rule": CADENCE_RULE, "recipe": name, "adopted_cadence": cadence,
               "trigger_origins": res["trigger_origins"], "trigger_ratio": TRIGGER_RATIO,
               "comparisons": comps, "run": run_info, "test_period_used": False}  # fmt: skip
    write_json(out / "drift_summary.json", summary)
    log("phase1.drift", recipe=name, cadence=cadence)
    return summary


def holdout_preflight(
    settings: Settings, geo: dict[str, Any], recipe: str, groups: list[str]
) -> dict[str, Any]:
    """Fit the frozen model (Phase 1 recipe + Phase 2 columns) on the last development fold,
    before the holdout marker exists: an error here cannot use up the single look at 2026."""
    from metropulse import external, phase2  # phase2 imports this module

    r = _research(settings)
    fold = dev_folds(r, "selection")[-1]
    df = dev_frame(settings, geo)
    df = df[df["target_date"] >= fold.train_start].reset_index(drop=True)
    if groups:
        df = external.add_external(
            df, external.load_tables(settings), phase2.boroughs(settings), groups
        )
    extra = tuple(c for g in groups for c in external.GROUPS[g])
    models, seconds, v_mae = fit_recipe(settings, recipe, df, fold.origin, extra)
    test = df[fold.masks(df["target_date"])["test"]]
    mae = float(np.mean(np.abs(predict_recipe(models, test) - test["target"].to_numpy(float))))
    return {"fold": fold.name, "recipe": recipe, "external": groups, "fit_seconds": seconds,
            "valid_mae": v_mae, "test_mae": mae, "dev_data_only": True}  # fmt: skip


def run_holdout(settings: Settings, geo: dict[str, Any]) -> dict[str, Any]:
    """The single look at 2026-01..2026-10 (ADR-0013). Refuses to run twice."""
    r = _research(settings)
    out = out_dir(settings)
    marker, started = out / "holdout.json", out / "holdout_started.json"
    for m in (marker, started):
        if m.exists():
            raise RuntimeError(f"{m} exists: the unseen period was already scored once (ADR-0013)")
    from metropulse import external, phase2, phase4, phase9  # they import this module
    from metropulse import probabilistic as pr

    groups = phase2.adopted_groups(settings)  # refuses before the Phase 2 decision exists
    interval_method = phase4.adopted_method(settings)  # and before the Phase 4 decision
    phase4.check_holdout_method(interval_method)
    extra = tuple(c for g in groups for c in external.GROUPS[g])
    run_info = run_metadata(settings)
    winner = str(json.loads((out / "select_summary.json").read_text("utf-8"))["winner"])
    cadence = str(json.loads((out / "drift_summary.json").read_text("utf-8"))["adopted_cadence"])
    recipe = winner if winner in CADENCE_RECIPES else "lgb_incumbent"
    # Development data only, and before the marker: an error here costs nothing.
    frozen_meta, frozen = phase9.load_frozen(settings)  # ADR-0021: refuses if anything changed
    preflight = holdout_preflight(settings, geo, recipe, groups)
    write_json(out / "holdout_preflight.json", preflight)
    calib = phase4.holdout_calibration(
        settings, geo, recipe, groups, cadence
    )  # on the adopted cadence
    calib.to_parquet(work_dir(settings) / "holdout_interval_calibration.parquet")
    # Written before any 2026 value is read: a crash after this point cannot be followed by a
    # silent second attempt (re-running needs this file removed by hand, and saying so).
    write_json(started, {"winner": winner, "cadence": cadence, "external": groups, "interval_method": interval_method,
                         "preflight": preflight, "frozen_model_sha256": frozen_meta["model_sha256"], "run": run_info})  # fmt: skip
    df = feature_frame(settings, geo, r.final_end)
    if groups:
        df = external.add_external(
            df, external.load_tables(settings), phase2.boroughs(settings), groups
        )
    start = r.dev_end + timedelta(days=1)
    # the frozen model is a separate fit when it is not the plain incumbent (Phase 1 recipe + Phase 2 columns)
    separate = recipe != "lgb_incumbent" or bool(extra)
    # the saved frozen model is the static fit at `start` (ADR-0021), never a refit
    inc = cadence_predictions(
        settings, df, "lgb_incumbent", start, r.final_end, {} if separate else {start: frozen}
    )
    win = (
        cadence_predictions(settings, df, recipe, start, r.final_end, {start: frozen}, extra)
        if separate
        else inc
    )
    m0 = make_fold("h", start, r).masks(df["target_date"])
    p = phase9.reference_frame(inc["rows"], {"lgb_incumbent": inc["static"],
                                             **{f"winner_{c}": win[c] for c in phase9.CADENCES}},
                               segments_from(df[m0["train"]]))  # fmt: skip
    p["fold"] = "holdout"
    candidates = ["seasonal_naive", "hist_median_4wk"]
    if separate:
        candidates.append("winner_static")
    if cadence != "static":
        p["winner_cadence"] = p[f"winner_{cadence}"]
        candidates.append("winner_cadence")
    alpha = 0.05 / len(candidates)
    reps = max(r.bootstrap_reps, math.ceil(20 / (alpha / 2)))
    comps = [{"model": c, "reference": "lgb_incumbent",
              **compare(p, c, "lgb_incumbent", r.bootstrap_block_days, reps, settings.seed, alpha)} for c in candidates]  # fmt: skip
    models = ["lgb_incumbent", *candidates]
    acc = []
    for sname, part in [("all", p), *[(f"horizon {h}", p[p["horizon"] == h]) for h in r.horizons],
                        *[(s, p[p["segment"] == s]) for _, _, s in VOLUME_SEGMENTS]]:  # fmt: skip
        y = part["target"].to_numpy(float)
        for mdl in models:
            e = part[mdl].to_numpy(float) - y
            acc.append({"slice": sname, "model": mdl, "rows": len(part), "mae": float(np.abs(e).mean()),
                        "wape": float(np.abs(e).sum() / y.sum()) if y.sum() > 0 else float("nan")})  # fmt: skip
    p["month"] = pd.to_datetime(p["target_date"]).dt.strftime("%Y-%m")
    for month, part in p.groupby("month"):
        y = part["target"].to_numpy(float)
        for mdl in models:
            acc.append({"slice": f"month {month}", "model": mdl, "rows": len(part),
                        "mae": float(np.abs(part[mdl].to_numpy(float) - y).mean()),
                        "wape": float(np.abs(part[mdl].to_numpy(float) - y).sum() / y.sum())})  # fmt: skip
    # Intervals of the frozen model (ADR-0016), scored on the same single look.
    final = next(c for c in ("winner_cadence", "winner_static", "lgb_incumbent") if c in p)
    rows = p[
        ["zone", "horizon", "target_time", "target_date", "target", "borough_name", "segment"]
    ].assign(pred=p[final])
    q = phase4.holdout_intervals(settings, interval_method, calib, rows)
    # ADR-0021: the same method calibrated on development rows only
    q_frozen = phase4.holdout_intervals(settings, interval_method, calib, rows, adaptive=False)
    np.savez(work_dir(settings) / "holdout_quantiles.npz", adaptive=q, frozen=q_frozen)
    iscores = pr.scores(p["target"].to_numpy(float), q)
    intervals = {"method": interval_method, "point_column": final, "all": pr.summarise(iscores),
                 "by_month": {str(k): pr.summarise(g) for k, g in iscores.groupby(p["month"].to_numpy())}}  # fmt: skip
    write_json(out / "holdout_intervals.json", intervals)
    pd.DataFrame(acc).to_csv(out / "holdout_accuracy.csv", index=False)
    pd.DataFrame(comps).to_csv(out / "holdout_comparisons.csv", index=False)
    p.to_parquet(work_dir(settings) / "holdout_predictions.parquet")
    result = {"period": [str(start), str(r.final_end)], "winner": winner, "recipe": recipe, "cadence": cadence, "external": groups, "intervals": intervals["all"],
              "rows": len(p), "comparisons": comps, "run": run_info, "scored_once": True}  # fmt: skip
    write_json(marker, result)
    log("phase1.holdout", winner=winner, rows=len(p))
    return result


# ---------------------------------------------------------------- report

CANDIDATE_NAMES = {"lgb_incumbent": "LightGBM, original tuned recipe (incumbent)", "lgb_optuna": "LightGBM, Optuna",
                   "xgb_optuna": "XGBoost, Optuna", "cat_optuna": "CatBoost, Optuna",
                   "lgb_knn": "Incumbent + k-nearest-zone features", "lgb_flow": "Incumbent + flow-graph features",
                   "lgb_selected": "Incumbent, SHAP-selected features", "hurdle": "Hurdle model (low-volume zones)",
                   "zip_glm": "Zero-inflated Poisson GLM (low-volume zones)", "ens_mean": "Mean of the three tuned libraries",
                   "ens_stack": "Stacked ensemble (weights from earlier folds)", "mint_zone": "MinT-reconciled zone forecasts"}  # fmt: skip


def _md(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            "| "
            + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in r)
            + " |"
        )
    return head + "\n".join(rows) + "\n"


def _ci_cell(x: pd.DataFrame, reference: bool) -> str:
    if not len(x) or pd.isna(x["fw_ci_low"].iloc[0]):
        return "reference" if reference else "n/a"
    return f"{x['ratio'].iloc[0]:.4f} [{x['fw_ci_low'].iloc[0]:.4f}, {x['fw_ci_high'].iloc[0]:.4f}]"


def write_report(settings: Settings) -> Path:
    """Markdown summary of every Phase 1 output that exists (later stages may not have run)."""
    out = out_dir(settings)
    lines = [f"# Phase 1 advanced forecasting: profile `{settings.profile}`", "",
             "Protocol: docs/adr/0013-phase1-advanced-forecasting-protocol.md. Development data only up to "
             "2025-12-31 for every stage before the holdout. Every number below is read from the CSV/JSON files "
             "in this directory.", ""]  # fmt: skip
    hpo = [
        json.loads((out / f"hpo_{f}.json").read_text("utf-8"))
        for f in FAMILIES
        if (out / f"hpo_{f}.json").exists()
    ]
    if hpo:
        lines += ["## Optuna search (2024 tuning folds, 25% row sample)", "",
                  _md(pd.DataFrame([{"library": h["family"], "trials": h["trials_finished"], "pruned": h["pruned"],
                                     "best mean MAE": h["best_value_mae"], "best trial": h["best_trial"],
                                     "best params": json.dumps(h["best_params"])} for h in hpo]))]  # fmt: skip
    if (out / "select_summary.json").exists():
        s = json.loads((out / "select_summary.json").read_text("utf-8"))
        comps = pd.read_csv(out / "select_comparisons.csv")
        acc = pd.read_csv(out / "select_accuracy.csv")
        cost = pd.read_csv(out / "select_costs.csv").set_index("candidate").to_dict("index")
        dec = pd.DataFrame(s["decisions"]).set_index("candidate")
        rows = []
        for cand in ["lgb_incumbent", *CANDIDATES]:
            a = acc[(acc["slice"] == "all zones") & (acc["candidate"] == cand)]
            c = comps[(comps["slice"] == "all zones") & (comps["candidate"] == cand)]
            lo = comps[(comps["slice"] == "low-volume zones") & (comps["candidate"] == cand)]
            ho = comps[(comps["slice"] == "near holiday") & (comps["candidate"] == cand)]
            ref = cand == "lgb_incumbent"
            cst = cost.get(cand, {})
            rows.append({"candidate": CANDIDATE_NAMES.get(cand, cand), "MAE": float(a["mae"].iloc[0]),
                         "WAPE": float(a["wape"].iloc[0]), "ratio all [simult.]": _ci_cell(c, ref),
                         "low-volume": _ci_cell(lo, ref), "near holiday": _ci_cell(ho, ref),
                         "fit s (4 folds)": float(cst.get("fit_seconds", float("nan"))),
                         "latency ms (263 rows)": float(cst.get("latency_ms_263", float("nan"))),
                         "passes rule": "" if cand == "lgb_incumbent" else str(bool(dec.loc[cand, "passes"]))})  # fmt: skip
        lines += ["## Model selection (four 2025 folds)", "", f"Rule: {s['rule']}.", "",
                  f"Bonferroni family: {s['family_size']} comparisons. **Winner: `{s['winner']}`.**", "",
                  _md(pd.DataFrame(rows), ".4g")]  # fmt: skip
        st = s["feature_stability"]
        lines += ["## Feature stability (SHAP shares on each fold's validation rows)", "",
                  f"Mean pairwise Kendall tau {st['mean_kendall_tau']:.3f} (minimum {st['min_kendall_tau']:.3f}); "
                  f"mean top-5 Jaccard {st['mean_top5_jaccard']:.3f}.", "",
                  _md(pd.read_csv(out / "feature_shap_shares.csv").rename(columns={"Unnamed: 0": "feature"}), ".3f")]  # fmt: skip
        hier = pd.read_csv(out / "hierarchy_levels.csv")
        hs = hier.groupby(["level", "method"])[["mae", "wape"]].mean().reset_index()
        lines += ["## Hierarchy (mean over folds and horizons)", "", _md(hs, ".4g")]
        zi = pd.read_csv(out / "zero_inflation.csv")
        lines += ["## Zero inflation in low-volume zones", "", _md(zi, ".4g")]
    if (out / "drift_summary.json").exists():
        d = json.loads((out / "drift_summary.json").read_text("utf-8"))
        lines += ["## Retraining cadence over 2025", "", f"Rule: {d['rule']}. Recipe: `{d['recipe']}`. "
                  f"**Adopted: {d['adopted_cadence']}.** Error-triggered refits at: {', '.join(d['trigger_origins'])}.", "",
                  _md(pd.DataFrame(d["comparisons"])[["cadence", "ratio", "ci_low", "ci_high", "fw_ci_low", "fw_ci_high"]], ".4f")]  # fmt: skip
    if (out / "holdout.json").exists():
        h = json.loads((out / "holdout.json").read_text("utf-8"))
        lines += ["## Unseen evaluation 2026-01..2026-10 (scored once)", "",
                  f"Winner `{h['winner']}` (recipe `{h['recipe']}`), cadence `{h['cadence']}`, {h['rows']:,} forecasts.", "",
                  _md(pd.DataFrame(h["comparisons"])[["model", "reference", "ratio", "ci_low", "ci_high", "fw_ci_low", "fw_ci_high"]], ".4f"),
                  _md(pd.read_csv(out / "holdout_accuracy.csv").query("slice == 'all' or slice.str.startswith('horizon')"), ".4g")]  # fmt: skip
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
