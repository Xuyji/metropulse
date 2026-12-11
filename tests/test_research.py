"""Forecasting-study tests on a synthetic six-month panel (labeled synthetic; never reported)."""

from __future__ import annotations

import itertools
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from gold_io import write_gold
from metropulse.baselines import fit_count_glm, nb2_alpha
from metropulse.config import Settings, load_settings
from metropulse.evaluation import (
    Fold,
    block_bootstrap,
    compare,
    dev_folds,
    final_folds,
    make_fold,
    mase_by_zone,
    point_metrics,
    seasonal_scale,
)
from metropulse.features import nanmedian_frames
from metropulse.research import (
    comparison_table,
    persistence_check,
    prepare,
    run_cv,
    run_fold,
    run_tuning,
    segments_from,
)
from metropulse.study import STAGES, run_study, study_facts

RESEARCH = {
    "horizons": [1, 6, 24], "dev_end": "2023-05-31", "final_end": "2023-06-30",
    "train_window_days": 56, "validation_days": 7, "fold_test_days": 7,
    "tuning_origins": ["2023-04-01"], "selection_origins": ["2023-04-15", "2023-05-01"],
    "ablation_origins": ["2023-05-01"], "refit_origins": ["2023-06-15"], "tuning_trials": 2,
    "max_boosting_rounds": 30, "bootstrap_reps": 200, "bootstrap_block_days": 3, "shap_sample": 500,
}  # fmt: skip


def synthetic_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2023-01-01", "2023-06-30 23:00", freq="h")
    rows = []
    for z, scale in {1: 40.0, 2: 15.0, 3: 5.0, 4: 0.3, 5: 0.0, 6: 60.0}.items():
        how = hours.dayofweek * 24 + hours.hour
        lam = scale * (1 + 0.6 * np.sin(2 * np.pi * how / 24)) * (1.2 if z == 6 else 1.0)
        lam = lam * np.where(
            hours >= pd.Timestamp("2023-06-01"), 1.3, 1.0
        )  # a shift in the final month
        trips = rng.poisson(np.maximum(lam, 0))
        rows.append(pd.DataFrame({"zone": z, "hour": hours, "status": "ok", "trips": trips,
                                  "wait_p50": rng.uniform(200, 400, len(hours))}))  # fmt: skip
    p = pd.concat(rows, ignore_index=True)
    gap = p["hour"] == pd.Timestamp("2023-03-12 02:00")
    p.loc[gap, "status"] = "dst_gap"
    p.loc[gap, "trips"] = np.nan
    return p


@pytest.fixture(scope="module")
def study_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("study")
    cfg = root / "configs"
    (cfg / "profiles").mkdir(parents=True)
    real = Path(__file__).parents[1] / "configs"
    (cfg / "base.yaml").write_text((real / "base.yaml").read_text("utf-8"), encoding="utf-8")
    profile = {
        "data": {"start_month": "2023-01", "end_month": "2023-06", "sample_fraction": 1.0},
        "compute": {"threads": 2, "memory_limit": "2GB"},
        "paths": {"data_dir": (root / "data").as_posix(), "reports_dir": (root / "reports").as_posix()},
        "model": {"train_end": "2023-04-30", "calib_end": "2023-05-31", "boosting_rounds": 20},
        "stress_periods": [{"name": "june_shift", "start": "2023-06-01", "end": "2023-06-07"}],
        "research": RESEARCH,
    }  # fmt: skip
    (cfg / "profiles" / "small.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    settings = load_settings("small", cfg)
    gold = settings.paths.data_dir / "gold" / "small"
    gold.mkdir(parents=True)
    write_gold(synthetic_panel(), gold / "panel.parquet", "panel")
    zones = pd.DataFrame({"LocationID": range(1, 7), "Borough": ["Manhattan", "Queens"] * 3,
                          "Zone": [f"Z{i}" for i in range(1, 7)], "service_zone": "Boro Zone"})  # fmt: skip
    write_gold(zones, gold / "zones.parquet", "zones")
    bronze = settings.paths.data_dir / "bronze"
    bronze.mkdir(parents=True)
    files = {f"fhvhv_tripdata_2023-0{m}.parquet": {"sha256": f"{m:064d}"} for m in range(1, 7)}
    (bronze / "_manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    return settings


def test_point_metrics_and_zero_volume() -> None:
    y = np.array([0.0, 2.0, 4.0])
    m = point_metrics(y, np.array([0.0, 2.0, 4.0]))
    assert m["mae"] == 0 and m["wape"] == 0 and m["poisson_deviance"] == pytest.approx(0, abs=1e-5)
    m = point_metrics(y, np.array([1.0, 1.0, 5.0]))
    assert m["mae"] == 1 and m["wape"] == pytest.approx(3 / 6) and m["bias"] == pytest.approx(1 / 3)
    assert np.isnan(point_metrics(np.zeros(3), np.ones(3))["wape"])  # undefined, not infinite


def test_mase_is_undefined_for_zero_scale_zones() -> None:
    df = pd.DataFrame(
        {"zone": [1, 1, 2, 2], "target": [1.0, 3.0, 0.0, 0.0], "p": [2.0, 2.0, 1.0, 0.0]}
    )
    m = mase_by_zone(df, "p", pd.Series({1: 2.0, 2: 0.0}))
    assert m[1] == 0.5 and np.isnan(m[2])


def test_block_bootstrap_stays_inside_folds() -> None:
    segs = [np.arange(0, 10), np.arange(10, 25)]
    for idx in block_bootstrap(segs, block=4, reps=50, seed=0):
        assert len(idx) == 25
        assert set(idx[:10]) <= set(range(10)) and set(idx[10:]) <= set(range(10, 25))


def _cmp_frame(err_a: np.ndarray, err_b: np.ndarray) -> pd.DataFrame:
    n = len(err_a)
    days = pd.date_range("2023-01-01", periods=n, freq="D").date
    return pd.DataFrame({"fold": "f", "target_date": days, "target": 0.0, "a": err_a, "b": err_b})


def test_compare_identical_and_clearly_better() -> None:
    rng = np.random.default_rng(0)
    e = rng.uniform(1, 2, 60)
    same = compare(_cmp_frame(e, e), "a", "b", block=7, reps=300, seed=0)
    assert (
        same["ratio"] == 1
        and same["ci_low"] == pytest.approx(1)
        and same["ci_high"] == pytest.approx(1)
    )
    better = compare(_cmp_frame(0.5 * e, e), "a", "b", block=7, reps=300, seed=0)
    assert better["ratio"] == pytest.approx(0.5) and better["better_with_95pct_confidence"] == 1


def test_familywise_interval_is_wider_and_needs_enough_resamples() -> None:
    rng = np.random.default_rng(1)
    b = rng.uniform(1, 2, 120)
    a = b * rng.uniform(0.85, 1.1, 120)
    c = compare(_cmp_frame(a, b), "a", "b", block=7, reps=4000, seed=0, family_alpha=0.05 / 10)
    assert c["fw_ci_low"] <= c["ci_low"] and c["fw_ci_high"] >= c["ci_high"]
    assert c["fw_ci_high"] - c["fw_ci_low"] > c["ci_high"] - c["ci_low"]
    # Exactly the two-sided Bonferroni quantiles of the same resamples (catches a one-sided tail).
    days = np.arange(120)
    ratios = np.array([a[i].sum() / b[i].sum() for i in block_bootstrap([days], 7, 4000, 0)])
    lo, hi = np.quantile(ratios, [0.05 / 10 / 2, 1 - 0.05 / 10 / 2])
    assert (c["fw_ci_low"], c["fw_ci_high"]) == pytest.approx((lo, hi))
    with pytest.raises(ValueError, match="cannot resolve"):
        compare(_cmp_frame(a, b), "a", "b", block=7, reps=300, seed=0, family_alpha=0.05 / 10)


def test_comparison_table_corrects_only_the_pooled_family(study_settings: Settings) -> None:
    rng = np.random.default_rng(2)
    n = 60
    days = pd.date_range("2023-06-01", periods=n, freq="D").date
    frames = []
    for h in (1, 6, 24):
        target = rng.poisson(20, n).astype(float)
        frames.append(pd.DataFrame({"fold": "f", "target_date": days, "horizon": h, "target": target,
                                    "seasonal_naive": target + rng.normal(0, 4, n),
                                    "hist_median_4wk": target + rng.normal(0, 3, n),
                                    "lgb_tuned": target + rng.normal(0, 2, n)}))  # fmt: skip
    models = ["seasonal_naive", "hist_median_4wk", "lgb_tuned"]
    tab = comparison_table(pd.concat(frames, ignore_index=True), models, study_settings)
    pooled, per_h = tab[tab["horizon"] == "all"], tab[tab["horizon"] != "all"]
    assert len(pooled) == 4 and len(per_h) == 12  # 4 pairs: each baseline vs the other 2 models
    assert (pooled["family_alpha"] == 0.05 / 4).all() and pooled["fw_ci_low"].notna().all()
    assert per_h["fw_ci_low"].isna().all() and per_h["family_alpha"].isna().all()


def test_persistence_check_scores_lags_straight_from_the_panel(study_settings: Settings) -> None:
    tab = persistence_check(study_settings).set_index(["horizon", "model"])["mae"]
    panel = synthetic_panel()
    y = panel.pivot(index="hour", columns="zone", values="trips")
    test = y[y.index >= pd.Timestamp("2023-06-01")]
    expect = (y.shift(1).loc[test.index].fillna(0) - test).abs().stack().mean()
    assert tab[(1, "persistence")] == pytest.approx(expect)


def test_folds_never_reach_the_final_period(study_settings: Settings) -> None:
    r = study_settings.research
    assert r is not None
    for kind in ("tuning", "selection", "ablation"):
        for f in dev_folds(r, kind):
            assert f.test_end <= r.dev_end and f.train_start < f.valid_start < f.origin
    plan = final_folds(r)
    assert plan["static"][0].origin == r.dev_end + timedelta(days=1)
    refit = plan["refit"]
    assert refit[0].origin == plan["static"][0].origin and refit[-1].test_end == r.final_end
    assert all(
        a.test_end + timedelta(days=1) == b.origin for a, b in itertools.pairwise(refit)
    )  # contiguous


def test_config_rejects_dev_fold_reaching_final(study_settings: Settings) -> None:
    r = study_settings.research
    assert r is not None
    bad = r.model_dump() | {"selection_origins": (date(2023, 5, 28),)}
    with pytest.raises(ValidationError, match="past dev_end"):
        type(r).model_validate(bad)
    with pytest.raises(ValidationError, match="disjoint"):
        type(r).model_validate(r.model_dump() | {"tuning_origins": r.selection_origins})


def test_nanmedian_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    frames = [pd.DataFrame(rng.normal(size=(5, 3))) for _ in range(4)]
    frames[0].iloc[0, 0] = np.nan
    for f in frames:
        f.iloc[1, 1] = np.nan  # all-NaN cell
    stack = np.stack([f.to_numpy() for f in frames])
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        want = np.nanmedian(stack, axis=0)
    np.testing.assert_allclose(nanmedian_frames(frames).to_numpy(), want, rtol=1e-6)


def test_count_glms_recover_known_parameters() -> None:
    rng = np.random.default_rng(2)
    n = 40_000
    df = pd.DataFrame({c: np.expm1(rng.uniform(0, 3, n)) for c in
                       ["y_origin", "y_same_hour_last_week", "y_same_hour_4wk_mean", "y_roll24", "y_roll168", "city_origin"]})  # fmt: skip
    df["target_holiday"] = 0
    df["target_dow"] = rng.integers(0, 7, n)
    df["target_hour"] = rng.integers(0, 24, n)
    mu = np.exp(0.2 + 0.8 * np.log1p(df["y_same_hour_last_week"]))
    df["target"] = rng.poisson(mu)
    pois = fit_count_glm(df, "poisson")
    assert pois.params[2] == pytest.approx(0.8, abs=0.03)  # coefficient on log1p(last week)
    alpha = 0.5
    n_ = 1 / alpha
    y_nb = rng.negative_binomial(n_, n_ / (n_ + mu))
    assert nb2_alpha(y_nb.astype(float), mu.to_numpy()) == pytest.approx(alpha, abs=0.05)
    nb = fit_count_glm(df.assign(target=y_nb), "negbin")
    assert nb.family == "negbin" and nb.alpha == pytest.approx(alpha, abs=0.05)


def test_baseline_columns_align_with_target(study_settings: Settings) -> None:
    panel = synthetic_panel()
    df = prepare(panel, pd.read_parquet(study_settings.paths.data_dir / "gold" / "small" / "zones.parquet"),
                 study_settings)  # fmt: skip
    row = df[
        (df["zone"] == 1)
        & (df["horizon"] == 6)
        & (df["origin"] == pd.Timestamp("2023-04-20 10:00"))
    ].iloc[0]
    trips = panel.set_index(["zone", "hour"])["trips"]
    target = pd.Timestamp("2023-04-20 16:00")
    lags = [trips[(1, target - np.timedelta64(168 * k, "h"))] for k in range(1, 5)]
    assert row["y_same_hour_last_week"] == lags[0]
    assert row["y_same_hour_4wk_median"] == pytest.approx(float(np.median(lags)))


def test_final_period_cannot_influence_tuning_or_cv(study_settings: Settings) -> None:
    gold = study_settings.paths.data_dir / "gold" / "small"
    panel, zones = synthetic_panel(), pd.read_parquet(gold / "zones.parquet")
    tampered = panel.copy()
    tampered.loc[tampered["hour"].dt.date > date(2023, 5, 31), "trips"] *= 1000
    a = prepare(panel, zones, study_settings)
    b = prepare(tampered, zones, study_settings)
    out = study_settings.paths.reports_dir / "generated" / "actual" / "small" / "research"
    best_a = run_tuning(study_settings, a)
    cv_a = run_cv(study_settings, a)["overall"]
    best_b = run_tuning(study_settings, b)
    cv_b = run_cv(study_settings, b)["overall"]
    assert best_a == best_b
    pd.testing.assert_frame_equal(cv_a, cv_b)
    assert (out / "best_params.json").exists()


def test_full_study_writes_every_artifact(study_settings: Settings) -> None:
    run_study(study_settings, track=False)
    out = study_settings.paths.reports_dir / "generated" / "actual" / "small" / "research"
    figs = sorted(p.name for p in (out / "figures").glob("*.png"))
    assert len(figs) == 13, figs
    assert len(list((out / "model_cards").glob("*.md"))) == 6
    final = pd.read_parquet(
        study_settings.paths.data_dir / "gold" / "small" / "research" / "final_predictions.parquet"
    )
    assert final["target_date"].min() > date(2023, 5, 31)
    assert final["lgb_tuned_refit"].notna().all() and final["negbin_glm_refit"].notna().all()
    comps = pd.read_csv(out / "final_comparisons.csv")
    assert comps.loc[comps["horizon"] == "all", "fw_ci_low"].notna().all()
    persistence = pd.read_csv(out / "final_persistence.csv")  # a plain full run writes it
    assert set(persistence["model"]) == {"persistence", "seasonal_naive"}
    first = json.loads((out / "run.json").read_text("utf-8"))["stage_runs"]
    assert set(first) == set(STAGES)
    run_study(study_settings, stages=("persistence",), track=False)
    again = json.loads((out / "run.json").read_text("utf-8"))["stage_runs"]
    assert again["final"] == first["final"]  # a partial re-run leaves the other stages' records
    assert set(again) == set(STAGES)
    assert {"lgb_tuned", "negbin_glm", "poisson_glm"} <= set(
        comps.loc[comps["reference"] == "seasonal_naive", "model"]
    )
    hier = pd.read_csv(out / "final_hierarchy.csv")
    assert set(hier["level"]) == {"zone", "borough", "city"}
    results = (out / "results.md").read_text(encoding="utf-8")
    assert "Final test" in results and "Ablation" in results
    shap = pd.read_csv(out / "final_shap.csv")
    assert shap["mean_abs_shap"].ge(0).all() and len(shap) > 10
    model_cols = [
        "seasonal_naive",
        "hist_median_4wk",
        "poisson_glm",
        "negbin_glm",
        "lgb_default",
        "lgb_tuned",
    ]
    assert final[model_cols].notna().all().all()
    tuning = pd.read_csv(out / "tuning_summary.csv")
    best = json.loads((out / "best_params.json").read_text("utf-8"))
    assert best["best_trial"] == tuning.sort_values("mean_mae")["trial"].tolist()[0]
    city = hier[(hier["level"] == "city") & (hier["model"] == "lgb_tuned")]
    assert city["n"].sum() == final[["target_time", "horizon"]].drop_duplicates().shape[0]
    borough = hier[(hier["level"] == "borough") & (hier["model"] == "lgb_tuned")]
    assert (
        borough["n"].sum()
        == final[["target_time", "horizon", "borough_name"]].drop_duplicates().shape[0]
    )
    refit = comps[
        comps["reference"].isin(["lgb_tuned", "negbin_glm"]) & comps["model"].str.endswith("_refit")
    ]
    assert len(refit) == 2 * 4  # two refit models x (all + 3 horizons)
    card = (out / "model_cards" / "lgb_tuned.md").read_text(encoding="utf-8")
    assert (
        "final test 2023-06-01..2023-06-30" in card.lower()
        and "2025" not in card
        and "364" not in card
    )
    assert "Quarterly refit vs frozen" in card
    assert "zero_forecast_positive_share" in results


def test_mlflow_tracker_logs_params_and_metrics(study_settings: Settings) -> None:
    mlflow = pytest.importorskip("mlflow")  # optional `tracking` extra; CI does not install it
    from metropulse.tracking import mlflow_tracker

    track = mlflow_tracker(study_settings, "metropulse-test", {"profile": "test"})
    track("unit_run", {"objective": "poisson", "num_leaves": 63}, {"mae": 1.25})
    runs = mlflow.search_runs(experiment_names=["metropulse-test"])
    row = runs[runs["tags.mlflow.runName"] == "unit_run"].iloc[0]
    assert row["metrics.mae"] == 1.25 and row["params.num_leaves"] == "63"
    assert row["tags.profile"] == "test"


def test_fold_masks_never_train_on_or_after_the_origin(study_settings: Settings) -> None:
    r = study_settings.research
    assert r is not None
    fold: Fold = make_fold("f", date(2023, 4, 15), r)
    days = pd.Series(pd.date_range("2023-01-01", "2023-06-30", freq="D").date)
    m = fold.masks(days)
    for part in ("fit", "valid", "train"):
        assert days[m[part]].max() < fold.origin
    assert days[m["train"]].min() == fold.train_start
    assert days[m["test"]].min() == fold.origin and days[m["test"]].max() == fold.test_end
    assert not (m["fit"] & m["valid"]).any() and (m["fit"] | m["valid"]).equals(m["train"])


def test_seasonal_scale_is_mean_absolute_weekly_change() -> None:
    train = pd.DataFrame(
        {"zone": [1, 1], "target": [3.0, 1.0], "y_same_hour_last_week": [1.0, 3.0]}
    )
    assert seasonal_scale(train)[1] == 2.0  # |3-1| and |1-3|, not their signed mean (0)


def test_run_fold_segments_come_from_training_rows(study_settings: Settings) -> None:
    gold = study_settings.paths.data_dir / "gold" / "small"
    r = study_settings.research
    assert r is not None
    fold = dev_folds(r, "selection")[0]
    panel = synthetic_panel()
    in_test = (panel["hour"].dt.date >= fold.origin) & (panel["hour"].dt.date <= fold.test_end)
    panel.loc[in_test & (panel["zone"] == 4), "trips"] *= (
        100  # volume jumps only in the test window
    )
    gap = panel["hour"] == pd.Timestamp(fold.origin) + pd.Timedelta(hours=10) - pd.Timedelta(days=7)
    panel.loc[gap, "status"] = "no_data"  # a test hour whose seasonal lag is missing
    panel.loc[gap, "trips"] = np.nan
    df = prepare(panel, pd.read_parquet(gold / "zones.parquet"), study_settings)
    pred, _timings, extras = run_fold(fold, df, study_settings, {}, [])
    expected = segments_from(df[fold.masks(df["target_date"])["train"]])
    assert expected[4] == "under_1_per_h"
    assert (pred["segment"] == pred["zone"].map(expected)).all()  # training rows decide, not test
    assert pred[["seasonal_naive", "hist_median_4wk"]].notna().all().all()  # fallback fills the gap
    assert extras["fallback_share"]["seasonal_naive"] > 0


def test_study_facts_come_from_config(study_settings: Settings) -> None:
    fx = study_facts(study_settings)
    assert fx["final"] == "final test 2023-06-01..2023-06-30"
    assert fx["cv"] == "2 selection folds of 7 days, origins 2023-04-15..2023-05-01"
    assert fx["fit_days"] == 49 and ("2023-06-15", "refit") in fx["events"]
    assert ("2023-06-01", "june_shift") in fx["events"]


def test_cli_stage_names_match_the_study() -> None:
    from metropulse.cli import RESEARCH_STAGES
    from metropulse.study import ALL_STAGES

    assert tuple(RESEARCH_STAGES) == ALL_STAGES


def test_compare_tables_flags_any_difference(tmp_path: Path) -> None:
    from metropulse.reproduce import compare_tables

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    base = pd.DataFrame({"model": ["x", "y"], "mae": [1.0, np.nan]})
    for name, other in {"same.csv": base, "moved.csv": base.assign(mae=[1.0 + 1e-6, np.nan]),
                        "nan.csv": base.assign(mae=[1.0, 2.0])}.items():  # fmt: skip
        base.to_csv(a / name, index=False)
        other.to_csv(b / name, index=False)
    res = compare_tables(a, b).set_index("table")
    assert res.loc["same.csv", "identical"] and res.loc["same.csv", "max_rel_diff"] == 0
    assert not res.loc["moved.csv", "identical"]
    assert not res.loc["nan.csv", "identical"] and res.loc["nan.csv", "max_rel_diff"] == float(
        "inf"
    )


def test_compare_tables_ignores_only_wall_clock_columns(tmp_path: Path) -> None:
    from metropulse.reproduce import compare_tables

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    base = pd.DataFrame(
        {"trial": [0, 1], "mae": [10.0, 11.0], "rounds": [100, 200], "fit_seconds": [5.0, 6.0]}
    )
    base.to_csv(a / "tuning_trials.csv", index=False)
    base.assign(fit_seconds=[9.0, 1.0]).to_csv(b / "tuning_trials.csv", index=False)
    base.to_csv(a / "cv_timings.csv", index=False)
    base.assign(mae=[10.0, 99.0]).to_csv(
        b / "cv_timings.csv", index=False
    )  # a real change in a timing table
    res = compare_tables(a, b).set_index("table")
    assert res.loc["tuning_trials.csv", "identical"]  # only the clock moved
    assert not res.loc["cv_timings.csv", "identical"]


def test_reproduce_matches_a_stored_study_exactly(study_settings: Settings, tmp_path: Path) -> None:
    from metropulse.reproduce import reproduce

    run_study(study_settings, ("tune", "cv", "final"), track=False)
    res = reproduce(study_settings, out_root=tmp_path / "repro")
    again = reproduce(
        study_settings, out_root=tmp_path / "repro", compare_only=True
    )  # re-compare, no re-run
    assert (
        again["tables_identical"] == res["tables_identical"]
        and again["run_commit"] == res["run_commit"]
    )
    assert res["best_params_identical"]
    assert res["tables_compared"] > 20 and res["tables_identical"] == res["tables_compared"], [
        t for t in res["tables"] if not t["identical"]
    ]


def test_block_bootstrap_resamples_short_segments_as_clusters() -> None:
    """Segments no longer than a block (e.g. near-holiday days) used to come back unchanged
    in every replicate, giving zero-width intervals; full-length folds are unaffected."""
    short = [np.arange(0, 3), np.arange(3, 6), np.arange(6, 8), np.arange(8, 11)]
    draws = block_bootstrap(short, block=7, reps=200, seed=0)
    assert len({tuple(sorted(d)) for d in draws}) > 10  # varies across replicates
    assert all(set(d) <= set(range(11)) for d in draws)
    long = [np.arange(0, 28), np.arange(28, 56)]
    old = block_bootstrap(long, block=7, reps=20, seed=3)
    mixed = block_bootstrap([*long, np.arange(56, 59)], block=7, reps=20, seed=3)
    assert all(
        np.array_equal(o, m[: len(o)]) for o, m in zip(old, mixed, strict=True)
    )  # same stream
