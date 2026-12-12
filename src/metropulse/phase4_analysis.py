"""Phase 4 analyses after the method decision (ADR-0016): uncertainty-aware anomaly detection,
accuracy versus calibration, and the report. Injected anomalies are SIMULATED and labelled so."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metropulse import external, phase1
from metropulse import probabilistic as pr
from metropulse.charts import GRID, SERIES, TEXT2, save_figure
from metropulse.config import Settings
from metropulse.intervals import fix_crossing
from metropulse.ops import log, run_metadata, write_json
from metropulse.phase4 import (
    _eval_slices,
    _regimes,
    add_months,
    months,
    out_dir,
    schedule,
    unusual_demand_days,
    usable_history,
    work_dir,
)
from metropulse.research import _research, load_frames

FLAG_P = 0.01
ZONE_DAY_Q = 0.05
INJECT_SHARE = 0.01
INJECT_FACTORS = (0.5, 1.5, 2.0)
MAD_K = 3.0
TAUS = np.array(pr.TAUS)


def _quantile_tails(q: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P(Y <= y), P(Y > y)) under the quantile function through the seven knots: linear
    between knots, exponential tails beyond the outer knots with the decay of the two
    outermost knots on that side (P(Y > y) = 0.025 exp(-(y - q0.975) / s), s = (q0.975 - q0.9)
    / ln 4, mirrored below). Each tail is computed directly, never as 1 - the other, which
    would round to 0 far out. A linear, clipped tail gave p = 0 to ~3% of rows under a
    correct model and a 3.2% false-alarm rate at p < 0.01."""
    qq = np.sort(q, axis=1) + 1e-3 * np.arange(len(TAUS))
    rows = np.arange(len(y))
    i = np.clip((y[:, None] > qq).sum(axis=1), 1, len(TAUS) - 1)
    lo, hi = qq[rows, i - 1], qq[rows, i]
    u = TAUS[i - 1] + (y - lo) * (TAUS[i] - TAUS[i - 1]) / (hi - lo)
    cdf, sf = u.copy(), 1 - u
    tail = TAUS[0]  # 0.025, the same on both sides
    s_hi = (qq[:, -1] - qq[:, -2]) / np.log(TAUS[1] / TAUS[0])
    s_lo = (qq[:, 1] - qq[:, 0]) / np.log(TAUS[1] / TAUS[0])
    above, below = y > qq[:, -1], y < qq[:, 0]
    up = tail * np.exp(-(y - qq[:, -1]) / s_hi)
    down = tail * np.exp(-(qq[:, 0] - y) / s_lo)
    sf, cdf = np.where(above, up, sf), np.where(above, 1 - up, cdf)
    cdf, sf = np.where(below, down, cdf), np.where(below, 1 - down, sf)
    return np.asarray(cdf), np.asarray(sf)


def tail_pvalues(method: str, hist: pd.DataFrame, test: pd.DataFrame, q: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    """Two-sided predictive tail p-value of each test row under `method` (ADR-0016):
    - static: rank of |residual| among past residuals of the same horizon and volume segment;
    - nb: randomised PIT under the negative binomial;
    - qr, cqr: PIT under the interpolated quantile function;
    - conformal methods: rank of the NB-normalised score among past scores (exact for
      nb_conformal; the pooled rank for its Mondrian, weighted and adaptive variants)."""
    y = test["target"].to_numpy(float)
    if method == "static":
        p = np.ones(len(test))
        r_hist = (hist["target"] - hist["pred"]).abs()
        r_test = (test["target"] - test["pred"]).abs().to_numpy(float)
        for key, idx in test.groupby(["horizon", "segment"]).indices.items():
            h, seg = cast(tuple[Any, Any], key)
            past = np.sort(
                r_hist[(hist["horizon"] == h) & (hist["segment"] == seg)].to_numpy(float)
            )
            if len(past) == 0:
                past = np.sort(r_hist.to_numpy(float))
            ge = len(past) - np.searchsorted(past, r_test[idx], side="left")
            p[idx] = (1 + ge) / (len(past) + 1)
        return p
    if method == "nb":
        alpha = pr.dispersion_by(hist)
        a = test["segment"].map(alpha).fillna(max(alpha.values())).to_numpy(float)
        u = pr.randomized_pit(y, np.maximum(test["pred"].to_numpy(float), 1e-6), a, rng)
        out: np.ndarray = np.minimum(2 * np.minimum(u, 1 - u), 1.0)
        return out
    if method in ("qr", "cqr"):
        cdf, sf = _quantile_tails(q, y)
        pq_: np.ndarray = np.minimum(2 * np.minimum(cdf, sf), 1.0)
        return pq_
    return pr.conformal_pvalues(hist, test)


def _winner_quantiles(method: str, hist: pd.DataFrame, test: pd.DataFrame, m: date, point: dict[date, pd.DataFrame],
                      settings: Settings, aci: pr.ACI | None) -> np.ndarray:  # fmt: skip
    if method == "static":
        out: np.ndarray = pr.static(hist, test)
        return out
    if method in pr.METHODS:
        q0: np.ndarray = pr.METHODS[method](hist, test)
        return q0
    if method == "aci":
        assert aci is not None
        return aci(hist, test)
    q = np.maximum(
        fix_crossing(
            pd.read_parquet(work_dir(settings) / f"quantiles_{m:%Y-%m}.parquet").to_numpy(float)
        ),
        0.0,
    )
    if method == "cqr":
        prev = add_months(m, -1)
        cal_q = np.maximum(
            fix_crossing(
                pd.read_parquet(work_dir(settings) / f"quantiles_{prev:%Y-%m}.parquet").to_numpy(
                    float
                )
            ),
            0.0,
        )
        return pr.cqr_from_quantiles(cal_q, point[prev]["target"].to_numpy(float), q)
    return q


# ---------------------------------------------------------------- anomaly detection


def run_anomaly(settings: Settings) -> dict[str, Any]:
    run_info = run_metadata(settings)
    out = out_dir(settings)
    winner = str(json.loads((out / "phase4_summary.json").read_text("utf-8"))["winner"])
    panel, zones = load_frames(settings)
    tables = external.load_tables(settings)
    boroughs = dict(zip(zones["LocationID"].astype(int), zones["Borough"].astype(str), strict=True))
    unusual = unusual_demand_days(panel)
    stress = [(p.name, p.start, p.end) for p in settings.stress_periods]
    first, eval_start, eval_end, _ = schedule(settings)
    point = {
        m: pd.read_parquet(work_dir(settings) / f"point_{m:%Y-%m}.parquet")
        for m in months(first, eval_end)
    }
    for frame in point.values():  # the columns the residual methods group by, as in phase4.evaluate
        frame["regime"] = _regimes(frame, tables, boroughs)
        frame["borough"] = frame["borough_name"]
    max_h = max(_research(settings).horizons)
    aci = pr.ACI(0.005) if winner == "aci" else None
    rng = np.random.default_rng(settings.seed)
    groups: list[pd.DataFrame] = []
    zone_days: list[pd.DataFrame] = []
    inject: list[dict[str, Any]] = []
    for m in months(eval_start, eval_end):
        hist = usable_history(
            pd.concat([p for k, p in point.items() if k < m], ignore_index=True), m, max_h
        )
        test = point[m].dropna(subset=["target"]).reset_index(drop=True)
        q = _winner_quantiles(winner, hist, test, m, point, settings, aci)
        p = tail_pvalues(winner, hist, test, q, rng)
        sl = _eval_slices(test, tables, unusual, stress)
        severe = sl.get("observed_severe_weather", np.full(len(test), "no"))
        kind = np.where(sl["stress_period"] != "none", "stress_period",
                        np.where(severe == "yes", "observed_severe_weather",
                                 np.where(sl["unusual_demand_day"] == "yes", "unusual_demand_day",
                                          np.where(sl["near_holiday"] == "yes", "near_holiday", "ordinary"))))  # fmt: skip
        mad = pr.mad_flags(hist, test, MAD_K)
        f = pd.DataFrame({"kind": kind, "flag": p < FLAG_P, "mad_flag": mad})
        groups.append(
            f.groupby("kind")
            .agg(rows=("flag", "size"), flags=("flag", "sum"), mad_flags=("mad_flag", "sum"))
            .reset_index()
        )
        zd = pr.zone_day_flags(test, p, ZONE_DAY_Q)
        day_kind = (
            pd.Series(kind, index=test.index)
            .groupby(test["target_time"].dt.normalize())
            .agg(lambda k: k.mode().iat[0])
        )
        zd["kind"] = zd["day"].map(day_kind)
        zone_days.append(
            zd.groupby("kind")
            .agg(zone_days=("flag", "size"), flagged=("flag", "sum"))
            .reset_index()
        )
        # SIMULATED anomalies: 1% of the month's zone-hours scaled by each factor
        idx = rng.choice(len(test), max(1, int(INJECT_SHARE * len(test))), replace=False)
        for factor in INJECT_FACTORS:
            t2 = test.copy()
            t2.loc[idx, "target"] = np.round(t2.loc[idx, "target"] * factor)
            p2 = tail_pvalues(winner, hist, t2, q, rng)[idx]
            m2 = pr.mad_flags(hist, t2, MAD_K)[idx]
            seg = t2.loc[idx, "segment"].to_numpy()
            for s in np.unique(seg):
                k = seg == s
                inject.append({"month": str(m), "factor": factor, "segment": s, "injected": int(k.sum()),
                               "detected": int((p2[k] < FLAG_P).sum()), "mad_detected": int(m2[k].sum())})  # fmt: skip
        log("phase4.anomaly", month=str(m))
    g = pd.concat(groups).groupby("kind").sum().reset_index()
    g["flag_rate"], g["mad_flag_rate"] = g["flags"] / g["rows"], g["mad_flags"] / g["rows"]
    z = pd.concat(zone_days).groupby("kind").sum().reset_index()
    z["zone_day_flag_rate"] = z["flagged"] / z["zone_days"]
    inj = pd.DataFrame(inject).groupby(["factor", "segment"]).sum(numeric_only=True).reset_index()
    tot = (
        inj.groupby("factor")[["injected", "detected", "mad_detected"]]
        .sum()
        .reset_index()
        .assign(segment="all")
    )
    inj = pd.concat([inj, tot], ignore_index=True)
    inj["recall"], inj["mad_recall"] = (
        inj["detected"] / inj["injected"],
        inj["mad_detected"] / inj["injected"],
    )
    g.to_csv(out / "anomaly_flag_rates.csv", index=False)
    z.to_csv(out / "anomaly_zone_days.csv", index=False)
    inj.to_csv(out / "anomaly_injection_SIMULATED.csv", index=False)
    ordinary = g.set_index("kind").loc["ordinary"]
    summary = {"winner": winner, "flag_p": FLAG_P, "nominal_false_alarm_rate": FLAG_P,
               "ordinary_flag_rate": float(ordinary["flag_rate"]), "ordinary_mad_flag_rate": float(ordinary["mad_flag_rate"]),
               "injection_note": "SIMULATED: 1% of 2025 zone-hours scaled by 0.5, 1.5 or 2 (rounded).",
               "pvalue_note": tail_pvalues.__doc__, "run": run_info}  # fmt: skip
    write_json(out / "anomaly_summary.json", summary)
    log("phase4.anomaly_done", ordinary_flag_rate=summary["ordinary_flag_rate"])
    return summary


# ---------------------------------------------------------------- accuracy versus calibration


def run_tradeoff(settings: Settings) -> dict[str, Any]:
    """(a) every interval method: MAE of its median, calibration error, WIS (from evaluate);
    (b) every Phase 1 selection candidate given nb_conformal intervals within each selection
    fold: first 14 days calibrate, last 14 days score (ADR-0016 amendment 8)."""
    out = out_dir(settings)
    overall = pd.read_csv(out / "overall.csv")
    methods = overall[
        ["method", "abs_err_median", "calibration_error", "wis", "cov_80", "width_80"]
    ]
    rows = []
    folds = sorted(phase1.work_dir(settings).glob("select_selection_*.parquet"))
    if not folds:
        raise FileNotFoundError("Phase 1 selection folds missing: run `phase1 --stage select`")
    meta = {"fold", "zone", "horizon", "target_time", "target_date", "target", "segment", "near_holiday",
            "borough_name", "y_same_hour_last_week", "y_same_hour_4wk_median", "y_roll168", "__index_level_0__"}  # fmt: skip
    for path in folds:
        f = pd.read_parquet(path).dropna(subset=["target"])
        days = pd.to_datetime(f["target_date"])
        cut = days.min() + pd.Timedelta(days=14)
        cal, test = f[days < cut], f[days >= cut].reset_index(drop=True)
        for name in [c for c in f.columns if c not in meta]:
            q = pr.nb_conformal(
                cal.assign(pred=np.maximum(cal[name], 0)),
                test.assign(pred=np.maximum(test[name], 0)),
            )
            s = pr.summarise(pr.scores(test["target"].to_numpy(float), q))
            rows.append({"fold": path.stem, "candidate": name, "rows": s["rows"], "mae": s["abs_err_median"],
                         "wis": s["wis"], "calibration_error": s["calibration_error"], "cov_80": s["cov_80"],
                         "width_80": s["width_80"]})  # fmt: skip
    c = pd.DataFrame(rows)
    w = c["rows"]
    cand = c.assign(**{k: c[k] * w for k in ("mae", "wis", "calibration_error", "cov_80", "width_80")}) \
        .groupby("candidate")[["rows", "mae", "wis", "calibration_error", "cov_80", "width_80"]].sum()  # fmt: skip
    for k in ("mae", "wis", "calibration_error", "cov_80", "width_80"):
        cand[k] = cand[k] / cand["rows"]
    cand = cand.reset_index().sort_values("mae")
    rho = float(cand["mae"].corr(cand["calibration_error"], method="spearman"))
    methods.to_csv(out / "tradeoff_methods.csv", index=False)
    cand.to_csv(out / "tradeoff_point_models.csv", index=False)
    summary = {"spearman_mae_vs_calibration_error_point_models": rho, "point_models": len(cand),
               "note": "nb_conformal within each Phase 1 selection fold: days 1-14 calibrate, days 15+ score.",
               "run": run_metadata(settings)}  # fmt: skip
    write_json(out / "tradeoff_summary.json", summary)
    return summary


# ---------------------------------------------------------------- report


def _md(df: pd.DataFrame, cols: list[str]) -> str:
    t = df[[c for c in cols if c in df]].copy()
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
    out = out_dir(settings)
    s = json.loads((out / "phase4_summary.json").read_text("utf-8"))
    overall = pd.read_csv(out / "overall.csv")
    slices = pd.read_csv(out / "slice_metrics.csv")
    pit = pd.read_csv(out / "nb_pit_histogram.csv")
    an = json.loads((out / "anomaly_summary.json").read_text("utf-8"))
    rates = pd.read_csv(out / "anomaly_flag_rates.csv")
    zd = pd.read_csv(out / "anomaly_zone_days.csv")
    inj = pd.read_csv(out / "anomaly_injection_SIMULATED.csv")
    tm = pd.read_csv(out / "tradeoff_methods.csv")
    tp = pd.read_csv(out / "tradeoff_point_models.csv")
    ts = json.loads((out / "tradeoff_summary.json").read_text("utf-8"))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(tp["mae"], tp["calibration_error"] * 100, color=SERIES[0], s=40, zorder=3)
    for _, r in tp.iterrows():
        ax.annotate(r["candidate"], (r["mae"], r["calibration_error"] * 100), textcoords="offset points",
                    xytext=(5, 3), fontsize=8, color=TEXT2)  # fmt: skip
    ax.set_xlabel("MAE (trips per zone-hour)")
    ax.set_ylabel("Calibration error (points)")
    ax.set_title("Point accuracy vs interval calibration (nb_conformal on each model)")
    ax.grid(color=GRID)
    fig_name = save_figure(
        fig, out / "tradeoff_point_models.png", "Phase 1 selection folds, 2025"
    ).name

    key = slices[slices["slice"].isin(["regime", "near_holiday", "observed_severe_weather", "unusual_demand_day",
                                       "stress_period"]) & slices["method"].isin(["static", s["winner"]])]  # fmt: skip
    text = f"""# Phase 4: probabilistic forecasting and uncertainty (2025, out of sample)

Protocol: docs/adr/0016-phase4-probabilistic-forecasting-protocol.md. Months:
{s["evaluation_months"][0]} to {s["evaluation_months"][-1]}. Decision rule: {s["rule"]}

**Adopted interval method: {s["winner"]}.**

## All methods (2025)
{
        _md(
            overall,
            [
                "method",
                "cov_50",
                "cov_80",
                "cov_95",
                "width_80",
                "wis",
                "pinball",
                "calibration_error",
                "abs_err_median",
                "zones_outside_75_85",
                "ratio",
                "fw_ci_low",
                "fw_ci_high",
            ],
        )
    }

## Decision per method
{_md(pd.DataFrame(s["decisions"]), list(pd.DataFrame(s["decisions"]).columns))}

## Regimes and stress (static vs the adopted method)
{_md(key, ["method", "slice", "value", "n", "cov_80", "width_80", "wis", "calibration_error"])}

## Negative binomial randomised PIT (uniform if well specified)
{_md(pit, list(pit.columns))}

## Uncertainty-aware anomaly detection ({an["winner"]})
Flag: two-sided tail p-value < {an["flag_p"]}. Ordinary hours flagged: {
        an["ordinary_flag_rate"]:.2%}
(nominal {an["nominal_false_alarm_rate"]:.0%}); the MAD baseline flags {
        an["ordinary_mad_flag_rate"]:.2%} of them.

{_md(rates, ["kind", "rows", "flag_rate", "mad_flag_rate"])}

Zone-days (Bonferroni over hours, Benjamini-Hochberg at 5% across zones per day):

{_md(zd, ["kind", "zone_days", "zone_day_flag_rate"])}

**SIMULATED** injected anomalies (1% of zone-hours):

{_md(inj[inj["segment"] == "all"], ["factor", "injected", "recall", "mad_recall"])}

By volume segment:

{_md(inj[inj["segment"] != "all"], ["factor", "segment", "injected", "recall", "mad_recall"])}

## Accuracy versus calibration
Interval methods (same point model):

{_md(tm, ["method", "abs_err_median", "calibration_error", "wis", "cov_80", "width_80"])}

Phase 1 point models, each with nb_conformal intervals ({ts["note"]}). Spearman correlation
between MAE and calibration error across {ts["point_models"]} models:
{ts["spearman_mae_vs_calibration_error_point_models"]:.2f}.

{_md(tp, ["candidate", "mae", "wis", "calibration_error", "cov_80", "width_80"])}

![tradeoff]({fig_name})

## Which guarantees hold here
| Method | Guarantee in theory | Assumption that fails here |
|---|---|---|
| split conformal / CQR | marginal coverage >= 1 - alpha in finite samples | exchangeability (hourly demand is autocorrelated and drifts) |
| Mondrian (`regime`, `geo`) | coverage within each group | exchangeability within the group; regimes are rare, groups small |
| weighted conformal | gap bounded by the weighted total-variation distance | the bound is not computable; the weights are a modelling choice |
| ACI | long-run average coverage -> 1 - alpha for any sequence | nothing conditional: any hour, zone or holiday can be badly covered |
| quantile regression | none in finite samples | consistency only |
| negative binomial | exact if the model is right | correct mean and dispersion |

The coverage numbers above are empirical: they are what these methods achieved on 2025, not
what theory guarantees.
"""
    path = out / "phase4_report.md"
    path.write_text(text, encoding="utf-8")
    return str(path)
