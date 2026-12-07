"""Run the forecasting study stage by stage and write its artifacts.

Stages: eda -> tune -> cv -> ablation -> final -> report. Each stage writes CSVs under
reports/generated/actual/<profile>/research/; `report` only reads those CSVs, so figures,
results.md and model cards can be regenerated without retraining.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from metropulse import charts
from metropulse.config import Settings
from metropulse.eda import eda_tables
from metropulse.features import FEATURES
from metropulse.ops import log, run_metadata, write_json
from metropulse.report import md_table
from metropulse.research import (
    MODELS,
    Tracker,
    _no_track,
    load_frames,
    out_dir,
    persistence_check,
    prepare,
    recompare,
    run_ablation,
    run_cv,
    run_final,
    run_tuning,
)
from metropulse.sources import month_range

# `compare` is a maintenance stage (rebuild comparison tables from cached predictions after the
# comparison method changes); a normal run gets those tables from `cv` and `final` already.
ALL_STAGES = ("eda", "tune", "cv", "ablation", "final", "compare", "persistence", "report")
STAGES = tuple(s for s in ALL_STAGES if s != "compare")


def data_fingerprint(settings: Settings) -> str:
    manifest = json.loads(
        (settings.paths.data_dir / "bronze" / "_manifest.json").read_text("utf-8")
    )
    months = month_range(settings.data.start_month, settings.data.end_month)
    shas = sorted(v["sha256"] for k, v in manifest["files"].items() if any(m in k for m in months))
    return hashlib.sha256("".join(shas).encode()).hexdigest()[:12]


def run_study(
    settings: Settings, stages: tuple[str, ...] = STAGES, track: bool = True
) -> dict[str, Any]:
    if settings.research is None:
        raise ValueError(f"profile {settings.profile!r} has no research section")
    run_info = run_metadata(settings)  # at the start: describes the code that ran, not its outputs
    out = out_dir(settings)
    (out / "figures").mkdir(exist_ok=True)
    timing: dict[str, float] = {}
    tracker: Tracker = _no_track
    if track and any(s in stages for s in ("tune", "cv", "ablation", "final")):
        from metropulse.tracking import mlflow_tracker

        tags = {"profile": settings.profile, "data_fingerprint": data_fingerprint(settings)}
        tracker = mlflow_tracker(settings, f"metropulse-research-{settings.profile}", tags)
    panel, zones = load_frames(settings)
    if "eda" in stages:
        s = time.perf_counter()
        t = eda_tables(panel, zones, settings)
        for name, tab in t.items():
            if isinstance(tab, pd.DataFrame):
                tab.to_csv(out / f"eda_{name}.csv", index=False)
        (out / "eda_summary.json").write_text(json.dumps(t["summary"], indent=2), encoding="utf-8")
        timing["eda"] = time.perf_counter() - s
    df = None
    for stage, fn in (
        ("tune", run_tuning),
        ("cv", run_cv),
        ("ablation", run_ablation),
        ("final", run_final),
    ):
        if stage in stages:
            if df is None:
                df = prepare(panel, zones, settings)
            s = time.perf_counter()
            fn(settings, df, tracker)
            timing[stage] = time.perf_counter() - s
    if "compare" in stages:  # no model is refit and no model is scored on the final test again
        s = time.perf_counter()
        recompare(settings)
        timing["compare"] = time.perf_counter() - s
    if "persistence" in stages:
        s = time.perf_counter()
        persistence_check(settings).to_csv(out / "final_persistence.csv", index=False)
        timing["persistence"] = time.perf_counter() - s
    if "report" in stages:
        write_report(settings)
    run_path = out / "run.json"
    prior = json.loads(run_path.read_text("utf-8")) if run_path.exists() else {}
    prior.setdefault("stage_seconds", {}).update({k: round(v, 1) for k, v in timing.items()})
    prior.update({"profile": settings.profile, "data_fingerprint": data_fingerprint(settings),
                  "research_config": settings.research.model_dump(mode="json"), "features": FEATURES})  # fmt: skip
    # One record per stage: a partial re-run must not claim its commit for stages it did not run.
    # Stages without an entry ran before per-stage records existed (provenance unknown).
    prior.pop("run", None)
    prior.setdefault("stage_runs", {}).update(dict.fromkeys(stages, run_info))
    write_json(run_path, prior)
    log(
        "study.run", profile=settings.profile, stages=sorted(timing), seconds=prior["stage_seconds"]
    )
    return prior


def study_facts(settings: Settings) -> dict[str, Any]:
    """Every design fact quoted in titles, cards and headings, taken from the config (never typed)."""
    r = settings.research
    if r is None:
        raise ValueError("profile has no research section")
    final_start = r.dev_end + timedelta(days=1)
    sel = sorted(r.selection_origins)
    return {
        "dev": f"development period {settings.data.first_day}..{r.dev_end}",
        "final": f"final test {final_start}..{r.final_end}",
        "cv": f"{len(sel)} selection folds of {r.fold_test_days} days, origins {sel[0]}..{sel[-1]}",
        "ablation_folds": len(r.ablation_origins),
        "horizons": ", ".join(f"{h} h" for h in r.horizons),
        "window": r.train_window_days,
        "fit_days": r.train_window_days - r.validation_days,
        "valid_days": r.validation_days,
        "events": [(str(p.start), p.name) for p in settings.stress_periods
                   if final_start <= p.start <= r.final_end]
                  + [(str(o), "refit") for o in r.refit_origins],
    }  # fmt: skip


def _read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv")


def write_report(settings: Settings) -> Path:
    out = out_dir(settings)
    fig = out / "figures"
    src = f"Source: NYC TLC HVFHV trip records; MetroPulse `{settings.profile}` profile (actual results)."
    fx = study_facts(settings)
    charts.monthly_trips(_read(out, "eda_monthly"), fig / "eda_monthly_trips.png", src)
    charts.hour_of_week_profile(
        _read(out, "eda_hour_of_week_profile"),
        fig / "eda_hour_of_week.png",
        src,
        f"Weekly shape of demand by borough (share of week, {fx['dev']})",
    )
    zones = _read(out, "eda_zones")
    charts.zone_volume(zones, fig / "eda_zone_volume.png", src)
    charts.acf_plot(_read(out, "eda_acf_city"), fig / "eda_acf_city.png", src)
    cv_h = _read(out, "cv_horizon")
    charts.wape_by_model_horizon(cv_h, MODELS, fig / "cv_wape.png", src,
                                 f"Rolling-origin CV ({fx['cv']}): WAPE by model and horizon")  # fmt: skip
    cv_c = _read(out, "cv_comparisons")
    charts.ratio_vs_reference(cv_c, MODELS, "seasonal_naive", fig / "cv_ratio_vs_seasonal_naive.png", src,
                              "CV: error relative to seasonal naive")  # fmt: skip
    fin_models = [*MODELS, "lgb_tuned_refit", "negbin_glm_refit"]
    fin_c = _read(out, "final_comparisons")
    charts.ratio_vs_reference(fin_c, fin_models, "seasonal_naive", fig / "final_ratio_vs_seasonal_naive.png",
                              src, f"{fx['final'].capitalize()}: error relative to seasonal naive")  # fmt: skip
    charts.wape_by_model_horizon(_read(out, "final_horizon"), fin_models, fig / "final_wape.png", src,
                                 f"{fx['final'].capitalize()}: WAPE by model and horizon")  # fmt: skip
    charts.weekly_wape(_read(out, "final_week"), ["seasonal_naive", "negbin_glm", "lgb_tuned", "lgb_tuned_refit"],
                       fig / "final_weekly_wape.png", src,
                       fx["events"], f"{fx['final'].capitalize()}: weekly error, frozen models vs refit")  # fmt: skip
    charts.borough_heatmap(
        _read(out, "final_borough"),
        fin_models,
        fig / "final_borough_heatmap.png",
        src,
        f"WAPE (%) by borough, {fx['final']} (darker = larger error)",
    )
    charts.zone_error_vs_volume(_read(out, "final_zone"), zones.set_index("zone")["mean_trips_per_hour"],
                                "lgb_tuned", fig / "final_zone_error_vs_volume.png",
                                src, fx["dev"], fx["final"])  # fmt: skip
    shap = _read(out, "final_shap")
    objective = json.loads((out / "best_params.json").read_text("utf-8"))["best_params"][
        "objective"
    ]
    # Poisson/Tweedie boosters have a log link: pred_contrib is on the raw (log) scale, not trips.
    shap_unit = "log-link raw-score units" if objective in ("poisson", "tweedie") else "trips"
    charts.horizontal_bars(list(shap["feature"]), list(shap["mean_abs_shap"]), fig / "final_shap.png", src,
                           f"Mean |SHAP| per feature, tuned LightGBM, sample of the {fx['final']}", f"Mean |SHAP| ({shap_unit})")  # fmt: skip
    abl = _read(out, "ablation")
    a = (
        abl[abl["dropped"] != "none (full model)"]
        .groupby("dropped")["mae_change_pct"]
        .mean()
        .sort_values(ascending=False)
    )
    charts.horizontal_bars(list(a.index), list(a.values), fig / "ablation.png", src,
                           f"Ablation: MAE change when a feature group is removed (mean of {fx['ablation_folds']} folds)",
                           "Change in MAE (%)")  # fmt: skip
    write_results_md(settings)
    write_model_cards(settings)
    return out


def _fmt(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]]


def write_results_md(settings: Settings) -> Path:
    out = out_dir(settings)
    eda = json.loads((out / "eda_summary.json").read_text("utf-8"))
    best = json.loads((out / "best_params.json").read_text("utf-8"))
    run = json.loads((out / "run.json").read_text("utf-8")) if (out / "run.json").exists() else {}
    point = [
        "model",
        "n",
        "mae",
        "rmse",
        "wape",
        "bias",
        "poisson_deviance",
        "zero_forecast_positive_share",
    ]
    comp = ["horizon", "model", "reference", "ratio", "ci_low", "ci_high", "days"]
    abl = _read(out, "ablation")
    tim = pd.concat(
        [
            _read(out, "cv_timings").assign(stage="cv"),
            _read(out, "final_timings").assign(stage="final"),
        ]
    )
    lines = [
        f"# Forecasting study results: profile `{settings.profile}` (generated, actual)",
        "",
        f"Data fingerprint `{run.get('data_fingerprint', 'n/a')}`. All numbers below are produced by",
        "`metropulse --profile study research`; see docs/research_report.md for interpretation.",
        "",
        "## Development-period EDA summary",
        md_table(pd.DataFrame([eda]).T.reset_index().rename(columns={"index": "statistic", 0: "value"})),
        "## Tuning (tuning folds only)",
        f"Best trial {best['best_trial']}: `{json.dumps(best['best_params'])}`",
        md_table(_read(out, "tuning_summary")),
        "## Rolling-origin CV (selection folds)",
        "### By horizon", md_table(_fmt(_read(out, "cv_horizon"), ["horizon", *point])),
        "### Comparisons (ratio of summed absolute errors, 95% block-bootstrap CI)",
        md_table(_fmt(_read(out, "cv_comparisons"), comp)),
        "### MASE (per zone, weekly seasonal scale from each fold's training window)",
        md_table(_read(out, "cv_mase").groupby(["horizon", "model"])[["mase_median", "zones_undefined"]].mean().reset_index()),
        "### By volume segment", md_table(_fmt(_read(out, "cv_segment"), ["segment", *point])),
        "### Count-model log score (mean negative log predictive likelihood)", md_table(_read(out, "cv_log_score")),
        "### Coherent bottom-up aggregation", md_table(_fmt(_read(out, "cv_hierarchy"), ["level", "horizon", "model", "mae", "wape"])),
        "## Ablation (tuned LightGBM)", md_table(abl),
        f"## {study_facts(settings)['final'].capitalize()} (scored once)",
        "Mean Poisson deviance floors a zero point forecast at 1e-6, so a zero forecast for a positive"
        " actual costs about 25 per row; `zero_forecast_positive_share` gives how often each model does this.",
        "### Overall", md_table(_fmt(_read(out, "final_overall"), point)),
        "### By horizon", md_table(_fmt(_read(out, "final_horizon"), ["horizon", *point])),
        "### Comparisons", md_table(_fmt(_read(out, "final_comparisons"), comp)),
        "### By borough", md_table(_fmt(_read(out, "final_borough"), ["borough_name", "model", "mae", "wape"])),
        "### By volume segment", md_table(_fmt(_read(out, "final_segment"), ["segment", "model", "mae", "wape"])),
        "### Stress periods", md_table(_fmt(_read(out, "final_stress"), ["stress", "model", "mae", "wape"])),
        "### By month", md_table(_fmt(_read(out, "final_month"), ["month", "model", "mae", "wape"])),
        "### MASE", md_table(_read(out, "final_mase")),
        "### Coherent bottom-up aggregation", md_table(_fmt(_read(out, "final_hierarchy"), ["level", "horizon", "model", "mae", "wape"])),
        "### Count-model log score", md_table(_read(out, "final_log_score")),
        "### Feature attribution (TreeSHAP and gain)",
        "SHAP values are in the booster's raw-score units: log scale for Poisson/Tweedie objectives.",
        md_table(_read(out, "final_shap")),
        "## Compute", md_table(tim.groupby(["stage", "model"])[["fit_seconds"]].agg(["mean", "max"]).round(1).reset_index().set_axis(
            ["stage", "model", "fit_s_mean", "fit_s_max"], axis=1)),
        f"Stage wall-clock seconds: {run.get('stage_seconds', {})}",
    ]  # fmt: skip
    path = out / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


CARD = {
    "seasonal_naive": ("Seasonal naive", "Trips in the same wall-clock hour one week before the target."),
    "hist_median_4wk": ("Four-week historical median", "Median of the same hour in each of the previous 4 weeks."),
    "poisson_glm": ("Poisson GLM", "Log-link Poisson regression, one fit per horizon, on log1p lags (origin hour, "
                    "same hour last week, 4-week mean, 24 h and 7 d means, citywide volume), a holiday flag and "
                    "Fourier harmonics of hour-of-week (statsmodels IRLS)."),
    "negbin_glm": ("Negative binomial (NB2) GLM", "Same design as the Poisson GLM; dispersion alpha estimated by the "
                   "Cameron-Trivedi auxiliary regression on the Poisson fit, then fixed."),
    "lgb_default": ("LightGBM, default configuration", "Global gradient-boosted trees over all zones and horizons "
                    "with LightGBM's default-style settings (see hyperparameters)."),
    "lgb_tuned": ("LightGBM, tuned", "Global gradient-boosted trees; configuration chosen by random search on "
                  "the tuning folds only."),
}  # fmt: skip
METRIC_COLS = [
    "horizon",
    "mae",
    "rmse",
    "wape",
    "bias",
    "poisson_deviance",
    "zero_forecast_positive_share",
]


def _training_text(key: str, fx: dict[str, Any]) -> str:
    if key in ("seasonal_naive", "hist_median_4wk"):
        return "No parameters; nothing is fitted."
    if key.endswith("_glm"):
        return f"Fit on the {fx['window']} days of targets before the fold origin."
    return (f"Fit on {fx['fit_days']} days of targets; early stopping on the last {fx['valid_days']} "
            "days before the fold origin.")  # fmt: skip


def write_model_cards(settings: Settings) -> list[Path]:
    out = out_dir(settings)
    cards = out / "model_cards"
    cards.mkdir(exist_ok=True)
    fx = study_facts(settings)
    cv, fin = _read(out, "cv_horizon"), _read(out, "final_horizon")
    seg, comps = _read(out, "final_segment"), _read(out, "final_comparisons")
    best = json.loads((out / "best_params.json").read_text("utf-8"))
    params_for = {"lgb_tuned": best["best_params"], "lgb_default": best["default_params"]}
    paths = []
    for key, (title, what) in CARD.items():
        params = params_for.get(key)
        refit = comps[(comps["model"] == f"{key}_refit") & (comps["reference"] == key)]
        body = [
            f"# Model card: {title}",
            "",
            "**Provenance: actual results.** Research model for historical replay of public data. Not "
            "deployed, not validated for operational use.",
            "",
            "## What it is", what, "",
            "## Training", f"{_training_text(key, fx)} Direct multi-horizon ({fx['horizons']}); no recursion.",
            *([f"Hyperparameters: `{json.dumps(params)}`"] if params else []), "",
            "## Intended use", "Benchmarking hourly completed-trip forecasts per NYC taxi zone.", "",
            "## Evaluation",
            f"Rolling-origin CV ({fx['cv']}):",
            md_table(_fmt(cv[cv["model"] == key], METRIC_COLS)),
            f"{fx['final'].capitalize()}, model frozen at the end of development:",
            md_table(_fmt(fin[fin["model"] == key], METRIC_COLS)),
            "By zone volume segment (segments from the training window):",
            md_table(_fmt(seg[seg["model"] == key], ["segment", "n", "mae", "wape"])),
            *(["Quarterly refit vs frozen (ratio of summed absolute errors, 95% block-bootstrap CI):",
               md_table(_fmt(refit, ["horizon", "ratio", "ci_low", "ci_high"]))] if len(refit) else []),
            "## Limitations",
            "- Target is completed trips, a censored lower bound on demand; unserved requests are invisible.",
            "- No weather or event inputs; holidays are federal only.",
            "- One final test period: a single realization, not a distribution of outcomes.",
            "",
            "## Data and privacy", "Aggregated zone-hour counts from public TLC records; no personal data.",
        ]  # fmt: skip
        p = cards / f"{key}.md"
        p.write_text("\n".join(body) + "\n", encoding="utf-8")
        paths.append(p)
    return paths
