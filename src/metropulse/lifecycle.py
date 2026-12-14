"""Phase 6 (ADR-0018) model lifecycle replay: retraining recommendations, champion-challenger
promotion, rollback, and automated quality gates. Historical replay of 2025, not a live feed."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from metropulse import drift, phase1, phase6
from metropulse.config import Settings
from metropulse.evaluation import compare
from metropulse.ops import log, run_metadata, write_json
from metropulse.registry import Registry

YEAR_START = date(2025, 1, 1)
REPS = 21_000  # resolves the Bonferroni tail of 52 weekly looks (0.05 / 52 / 2 x REPS >= 10)
MIN_SHADOW_WEEKS = 4
GUARD_WEEKS = 8
DRILL_SCALE = 1.3
KEYS = ["zone", "horizon", "origin"]
SLICE_KEYS = {"borough_horizon": ["borough_name", "horizon"], "hour_period": ["hour_period"],
              "near_holiday": ["near_holiday"]}  # fmt: skip


def _cal(settings: Settings) -> dict[str, Any]:
    path = phase6.out_dir(settings) / "phase6_monitor.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `phase6 --stage monitor` first")
    return dict(json.loads(path.read_text("utf-8")))


# ---------------------------------------------------------------- predictions


def frame_2025(settings: Settings, geo: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(dev rows of 2025, aligned frame with monthly-refit, static champion and challenger
    predictions, seasonal naive and slice labels). Fits are cached in the Phase 6 work dir."""
    df = phase1.dev_frame(settings, geo)
    rows = df[pd.to_datetime(df["target_date"]) >= pd.Timestamp(YEAR_START)].reset_index(drop=True)
    replay = phase6.replay_frame(settings)
    replay = replay[replay["target_time"] >= pd.Timestamp(YEAR_START)]
    frame = rows[[*KEYS, "target_time", "target_date", "target"]].merge(
        replay[[*KEYS, "pred", "snaive", "borough_name", "segment", "near_holiday", "hour_period", "week"]],
        on=KEYS, how="left", validate="one_to_one").rename(columns={"pred": "monthly"})  # fmt: skip
    if frame["monthly"].isna().any():
        raise ValueError("Phase 4 predictions do not cover every 2025 row")
    frame["champion"] = static_predictions(settings, df, rows, "lgb_incumbent")
    winner = str(
        json.loads((phase1.out_dir(settings) / "select_summary.json").read_text("utf-8"))["winner"]
    )
    if winner in phase1.CADENCE_RECIPES and winner != "lgb_incumbent":
        frame["challenger"], frame.attrs["challenger"] = (
            static_predictions(settings, df, rows, winner),
            winner,
        )
    else:  # the winner is the incumbent (or not refittable): challenge with monthly refits
        frame["challenger"], frame.attrs["challenger"] = frame["monthly"], "lgb_incumbent_monthly"
    return rows, frame


def static_predictions(settings: Settings, df: pd.DataFrame, rows: pd.DataFrame, recipe: str,
                       origin: date = YEAR_START) -> np.ndarray:  # fmt: skip
    # the cache key covers the recipe's families, parameters and features and the feature file
    spec = json.dumps(phase1.recipe_specs(settings, recipe), sort_keys=True, default=str)
    st = (phase1.work_dir(settings) / "dev_features.parquet").stat()
    key = hashlib.sha256(f"{spec}|{st.st_size}|{st.st_mtime_ns}|{len(rows)}".encode()).hexdigest()[
        :12
    ]
    path = phase6.work_dir(settings) / f"static_{recipe}_{origin}_{key}.parquet"
    if path.exists():
        cached: np.ndarray = pd.read_parquet(path)["pred"].to_numpy(float)
        return cached
    models, seconds, _ = phase1.fit_recipe(settings, recipe, df, origin)
    pred: np.ndarray = np.maximum(phase1.predict_recipe(models, rows), 0.0)
    pd.DataFrame({"pred": pred}).to_parquet(path)
    log("phase6.fit", recipe=recipe, origin=str(origin), seconds=round(seconds, 1))
    return pred


# ---------------------------------------------------------------- retraining recommendations


def skill_alarm(
    frame: pd.DataFrame, col: str, start: pd.Timestamp, cal: dict[str, Any]
) -> pd.Timestamp | None:
    """First CUSUM alarm on the daily skill ratio of `col` from `start`, standardised with the
    calibration-year mean and sd and the calibrated decision limit."""
    part = frame[frame["target_time"] >= start]
    daily = phase6.daily_concept(part.assign(pred=part[col]))
    c = cal["concept_drift"]["log_skill"]
    z = ((daily["log_skill"] - c["calibration_mean"]) / c["calibration_sd"]).to_numpy(float)
    alarms = drift.cusum_alarms(z, phase6.CUSUM_K, c["h"])
    return pd.Timestamp(daily.index[alarms[0]]) if alarms else None


def retrain_backtest(frame: pd.DataFrame, rows: pd.DataFrame, cal: dict[str, Any],
                     refit: Callable[[date], np.ndarray]) -> tuple[pd.Series, list[dict[str, Any]]]:  # fmt: skip
    """Start from the static champion; at each skill alarm, refit at the next month start and
    use that model from then on. `refit(origin)` returns predictions for every 2025 row."""
    pred = frame["champion"].to_numpy(float).copy()
    start, events = pd.Timestamp(YEAR_START), []
    while True:
        alarm = skill_alarm(frame.assign(current=pred), "current", start, cal)
        if alarm is None:
            break
        origin = (alarm + pd.offsets.MonthBegin(1)).date()
        if origin > date(2025, 12, 1):
            events.append(
                {"alarm": str(alarm.date()), "refit_origin": None, "note": "no month left in 2025"}
            )
            break
        later = pd.to_datetime(frame["target_date"]) >= pd.Timestamp(origin)
        pred[later.to_numpy()] = refit(origin)[later.to_numpy()]
        events.append({"alarm": str(alarm.date()), "refit_origin": str(origin)})
        start = pd.Timestamp(origin)
    return pd.Series(pred, index=frame.index), events


# ---------------------------------------------------------------- champion-challenger and rollback


def _cmp(
    part: pd.DataFrame, model: str, ref: str, seed: int, family_alpha: float | None = None
) -> dict[str, Any]:
    return compare(part.assign(fold="2025"), model, ref, 7, REPS, seed, family_alpha)


def slice_worse(part: pd.DataFrame, seed: int) -> list[str]:
    """Slices where the challenger is worse than the champion, Bonferroni over slices."""
    groups = [(f"{k}:{'/'.join(map(str, v if isinstance(v, tuple) else (v,)))}", g)
              for k, keys in SLICE_KEYS.items() for v, g in part.groupby(keys if len(keys) > 1 else keys[0])]  # fmt: skip
    alpha = 0.05 / len(groups)
    reps_needed = int(np.ceil(20 / alpha))
    worse = []
    for name, g in groups:
        c = compare(
            g.assign(fold="2025"), "challenger", "champion", 7, max(REPS, reps_needed), seed, alpha
        )
        if c.get("worse_familywise"):
            worse.append(name)
    return worse


def champion_challenger(settings: Settings, frame: pd.DataFrame, cal: dict[str, Any], weekly_gates: pd.Series,
                        label: str, force_week: int | None = None, drill: bool = False) -> dict[str, Any]:  # fmt: skip
    """Weekly shadow replay of 2025. `force_week` promotes at that week regardless of the test
    (rollback drill); `drill` multiplies the challenger's predictions by DRILL_SCALE from two
    weeks after its promotion."""
    reg_path = phase6.work_dir(settings) / f"registry_{label}.json"
    reg_path.unlink(missing_ok=True)
    reg = Registry(reg_path)
    champ, chall = (
        "lgb_incumbent@2025-01-01",
        f"{frame.attrs.get('challenger', 'challenger')}@2025-01-01",
    )
    reg.register(champ, {"recipe": "lgb_incumbent", "fit_origin": "2025-01-01"}, at="2025-01-01")
    reg.promote(champ, {"reason": "initial champion"}, at="2025-01-01")
    reg.register(
        chall,
        {"recipe": frame.attrs.get("challenger"), "fit_origin": "2025-01-01"},
        at="2025-01-01",
    )
    f = frame.copy()
    weeks = phase6.mondays(*phase6.EVAL_WEEKS)
    log_rows, promoted, rolled_back = [], None, None
    for i, w in enumerate(weeks):
        end = w + pd.Timedelta(days=7)
        seen = f[f["target_time"] < end]
        row: dict[str, Any] = {
            "week": str(w.date()),
            "champion": reg.champion(),  # as of the start of the week, from the registry
        }
        if promoted is None and i + 1 >= MIN_SHADOW_WEEKS:
            c = _cmp(seen, "challenger", "champion", settings.seed, 0.05 / len(weeks))
            data_ok = bool(weekly_gates.get(w, False))  # a week without a gate result fails
            ready = c["fw_ci_high"] < 1 and data_ok
            worse = slice_worse(seen, settings.seed) if ready else []
            row |= {
                "ratio": c["ratio"],
                "fw_ci_high": c["fw_ci_high"],
                "data_gates": data_ok,
                "slices_worse": ";".join(worse),
            }
            if (ready and not worse) or force_week == i:
                promoted = end
                reg.promote(chall, {"week": str(w.date()), "ratio": c["ratio"], "fw_ci_high": c["fw_ci_high"],
                                    "forced": force_week == i}, at=str(end.date()))  # fmt: skip
                if drill:
                    hit = (f["target_time"] >= promoted + pd.Timedelta(days=14)).to_numpy()
                    f.loc[hit, "challenger"] = f.loc[hit, "challenger"] * DRILL_SCALE
        elif (
            promoted is not None
            and rolled_back is None
            and end <= promoted + pd.Timedelta(weeks=GUARD_WEEKS)
        ):
            alarm = skill_alarm(seen, "challenger", promoted, cal)
            if alarm is not None:
                since = seen[seen["target_time"] >= promoted]
                c = _cmp(since, "champion", "challenger", settings.seed)
                row |= {"alarm": str(alarm.date()), "old_vs_new_ci_high": c["ci_high"]}
                if c["ci_high"] < 1:
                    rolled_back = end
                    reg.rollback({"alarm": str(alarm.date()), "old_vs_new_ratio": c["ratio"],
                                  "old_vs_new_ci_high": c["ci_high"]}, at=str(end.date()))  # fmt: skip
        log_rows.append(row)
    return {"label": label, "promoted_at": str(promoted.date()) if promoted is not None else None,
            "rolled_back_at": str(rolled_back.date()) if rolled_back is not None else None,
            "rollback_delay_days": float((rolled_back - promoted).days) if rolled_back is not None and promoted is not None else None,
            "weeks": log_rows, "events": reg.events}  # fmt: skip


# ---------------------------------------------------------------- gates


def weekly_data_gates(settings: Settings) -> pd.Series:
    """Per week: completeness and the week's month of validity within their calibrated bounds,
    schema and skew gates pass. Interval coverage is not a promotion gate: the challenger has
    no intervals (ADR-0018 amendment 2)."""
    out = phase6.out_dir(settings)
    comp = pd.read_csv(out / "completeness_weekly.csv", parse_dates=["window"])
    val = pd.read_csv(out / "validity_monthly.csv").set_index("window")["alert"].astype(bool)
    mon = _cal(settings)
    fixed = bool(mon["schema_gate_pass"]) and mon["skew_mismatches"] == 0
    month_ok = ~comp["window"].dt.strftime("%Y-%m").map(val).fillna(True).astype(
        bool
    )  # no month: fail
    return pd.Series(
        (~comp["alert"].astype(bool) & month_ok & fixed).to_numpy(), index=comp["window"]
    )


def gates(settings: Settings) -> pd.DataFrame:
    """The current state, as of the end of the 2025 replay. A failed gate blocks promotion."""
    out = phase6.out_dir(settings)
    mon = _cal(settings)
    path = out / "phase6_lifecycle.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `phase6 --stage lifecycle` first")
    life = json.loads(path.read_text("utf-8"))
    # the family files are saved in order of severity, so "last" needs a sort by date
    comp, val, cov = (
        pd.read_csv(out / f"{name}.csv").sort_values("window")
        for name in ("completeness_weekly", "validity_monthly", "coverage_weekly")
    )
    final = life["final_comparison"]
    rows = [
        ("data", "schema_compatible", mon["schema_gate_pass"], "required columns present with compatible types"),
        ("data", "training_serving_skew_zero", mon["skew_mismatches"] == 0, f"{mon['skew_mismatches']} mismatching values"),
        ("data", "completeness_last_week", not bool(comp["alert"].iloc[-1]), f"statistic {comp['statistic'].iloc[-1]:.2f} vs {comp['threshold'].iloc[-1]:.2f}"),
        ("data", "validity_last_month", not bool(val["alert"].iloc[-1]), f"statistic {val['statistic'].iloc[-1]:.2f} vs {val['threshold'].iloc[-1]:.2f}"),
        ("model", "coverage_last_4_weeks", not bool(cov["alert"].tail(4).any()), f"coverage {', '.join(f'{c:.3f}' for c in cov['coverage'].tail(4))}"),
        ("model", "challenger_beats_champion", final["fw_ci_high"] < 1, f"ratio {final['ratio']:.3f}, familywise upper {final['fw_ci_high']:.3f}"),
        ("model", "challenger_no_worse_slice", not life["final_slices_worse"], ";".join(life["final_slices_worse"]) or "none"),
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=["kind", "gate", "pass", "evidence"])


# ---------------------------------------------------------------- stage


def run_lifecycle(settings: Settings, geo: dict[str, Any]) -> dict[str, Any]:
    run_info = run_metadata(settings)
    cal = _cal(settings)
    df = phase1.dev_frame(settings, geo)
    rows, frame = frame_2025(settings, geo)

    def refit(origin: date) -> np.ndarray:
        return static_predictions(settings, df, rows, "lgb_incumbent", origin)

    triggered, events = retrain_backtest(frame, rows, cal, refit)
    p = frame.assign(never=frame["champion"], triggered=triggered)
    backtest = [{"policy": m, "vs": ref, **compare(p.assign(fold="2025"), m, ref, 7, 2000, settings.seed)}
                for m, ref in (("triggered", "never"), ("monthly", "never"), ("triggered", "monthly"))]  # fmt: skip
    gates_by_week = weekly_data_gates(settings)
    runs = [champion_challenger(settings, frame, cal, gates_by_week, "replay")]
    runs.append(
        champion_challenger(
            settings,
            frame,
            cal,
            gates_by_week,
            "drill",
            force_week=MIN_SHADOW_WEEKS - 1,
            drill=True,
        )
    )
    runs.append(
        champion_challenger(
            settings, frame, cal, gates_by_week, "drill_control", force_week=MIN_SHADOW_WEEKS - 1
        )
    )
    final = _cmp(
        frame,
        "challenger",
        "champion",
        settings.seed,
        0.05 / len(phase6.mondays(*phase6.EVAL_WEEKS)),
    )
    summary = {
        "provenance": "evaluation", "replay": "historical replay of public data, not a live feed",
        "challenger": frame.attrs["challenger"],
        "challenger_note": "Fitted without the Phase 2 external columns (the 2025 replay uses the Phase 1 frame only).",
        "retrain_events": events,
        "retrain_backtest": backtest, "refits": {"triggered": sum(e["refit_origin"] is not None for e in events), "monthly": 11, "never": 0},
        "rule_note": "Backtest uses the skill-ratio CUSUM part of the rule; interval coverage is not available for the static model.",
        "champion_challenger": runs, "final_comparison": final,
        "final_slices_worse": slice_worse(frame, settings.seed), "run": run_info,
    }  # fmt: skip
    out = phase6.out_dir(settings)
    write_json(out / "phase6_lifecycle.json", summary)
    pd.DataFrame([{"run": r["label"], **e, "evidence": json.dumps(e["evidence"])} for r in runs for e in r["events"]]
                 ).to_csv(out / "registry_events.csv", index=False)  # fmt: skip
    log("phase6.lifecycle", challenger=summary["challenger"], refits=summary["refits"]["triggered"])
    return summary


def run_gates(settings: Settings) -> tuple[bool, pd.DataFrame]:
    g = gates(settings)
    g.to_csv(phase6.out_dir(settings) / "gates.csv", index=False)
    write_json(
        phase6.out_dir(settings) / "gates.json",
        {"all_pass": bool(g["pass"].all()), "gates": g.to_dict("records")},
    )
    return bool(g["pass"].all()), g


# ---------------------------------------------------------------- report


def _table(rows: list[dict[str, Any]] | pd.DataFrame, cols: list[str]) -> str:
    t = pd.DataFrame(rows)
    if t.empty:
        return "_none_"
    t = t[[c for c in cols if c in t]]
    fmt = t.map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
    return (
        "| "
        + " | ".join(fmt.columns)
        + " |\n|"
        + "---|" * len(fmt.columns)
        + "\n"
        + "\n".join("| " + " | ".join(r) + " |" for r in fmt.to_numpy())
    )


def write_report(settings: Settings) -> str:
    """Markdown report from the monitor, lifecycle and gates outputs."""
    out = phase6.out_dir(settings)
    mon = _cal(settings)
    life = (
        json.loads((out / "phase6_lifecycle.json").read_text("utf-8"))
        if (out / "phase6_lifecycle.json").exists()
        else {}
    )
    gates = pd.read_csv(out / "gates.csv") if (out / "gates.csv").exists() else pd.DataFrame()
    methods = pd.read_csv(out / "method_comparison.csv")
    fam_rows = [{"family": f, **{k: v for k, v in i.items() if k != "alpha"}} for f, i in
                [(f"feature_drift ({s})", i) for s, i in mon["feature_drift"].items()]
                + [(f"prediction_drift ({s})", i) for s, i in mon["prediction_drift"].items()]
                + [("feature_missingness", mon["feature_missingness"]), ("completeness", mon["completeness"]),
                   ("validity (monthly)", mon["validity"])]]  # fmt: skip
    cd = mon["concept_drift"]
    text = f"""# Phase 6: model observability and data quality (historical replay)

> Monitoring replay of public TLC data for 2024-2025, not a live feed. Protocol:
> docs/adr/0018-phase6-observability-and-data-quality.md. Thresholds come from 2024 variability
> with a budget of one false alert per 26 weeks per family; 2025 shows how they behave.

## Thresholds and alert rates
Primary feature-drift statistic (pre-registered rule): **{mon["primary_drift_statistic"]}**.

{
        _table(
            fam_rows,
            [
                "family",
                "threshold",
                "calibration_windows",
                "calibration_alert_rate",
                "evaluation_alert_rate",
            ],
        )
    }

Concept drift (two-sided CUSUM, k = {phase6.CUSUM_K}):

{
        _table(
            [{"series": k, **v} for k, v in cd.items()],
            [
                "series",
                "h",
                "estimated_arl_days",
                "alarms_calibration",
                "alarms_evaluation",
                "changepoint_p_calibration",
                "changepoint_p_evaluation",
            ],
        )
    }

Interval coverage ({mon["coverage"]["method_monitored"]}): band {mon["coverage"]["band"][0]:.3f} to
{mon["coverage"]["band"][1]:.3f}; calibration alert rate {
        mon["coverage"]["calibration_alert_rate"]:.1%},
evaluation {mon["coverage"]["evaluation_alert_rate"]:.1%}.

Slices: {mon["slices"]["slices"]} slices, BH q = {mon["slices"]["q"]}; flag rate
{mon["slices"]["flag_rate_calibration"]:.1%} (2024) and {
        mon["slices"]["flag_rate_evaluation"]:.1%} (2025);
weeks of silent degradation in 2025: {mon["slices"]["silent_weeks_evaluation"]}.

## Method comparison (injected problems, matched false-alert budget)
{
        _table(
            methods,
            [
                "injection",
                "method",
                "detection_rate",
                "baseline_alert_rate",
                "detection_delay_days",
                "detected_within_28_days",
            ],
        )
    }

## Data quality
Schema contract passes for every month: **{mon["schema_gate_pass"]}**. Training-serving skew:
**{mon["skew_mismatches"]}** mismatching feature values.

## Retraining recommendations (2025 backtest)
{_table(life.get("retrain_backtest", []), ["policy", "vs", "ratio", "ci_low", "ci_high"])}

Refits: {life.get("refits", {})}. {life.get("rule_note", "")}

## Champion-challenger and rollback
Challenger: {life.get("challenger", "n/a")}. {life.get("challenger_note", "")}

{
        _table(
            [
                {k: r[k] for k in ("label", "promoted_at", "rolled_back_at", "rollback_delay_days")}
                for r in life.get("champion_challenger", [])
            ],
            ["label", "promoted_at", "rolled_back_at", "rollback_delay_days"],
        )
    }

## Quality gates (end of the 2025 replay)
{_table(gates, ["kind", "gate", "pass", "evidence"])}

## Limits
- 43 calibration weeks make a 1-in-26 threshold an extrapolation (GEV fit by L-moments); the 2025 alert
  rates are the check, and 2025 is not guaranteed to be free of real change.
- Thresholds flag departures from 2024 behaviour, not from a true in-control state.
- Coverage is monitored for a residual interval method; the static champion in the backtest
  has no intervals, so its retraining rule uses the skill CUSUM only.
"""
    path = out / "phase6_report.md"
    path.write_text(text, encoding="utf-8")
    return str(path)
