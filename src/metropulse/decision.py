"""Policy comparison and sensitivity analysis for the hypothetical fleet (all outputs SIMULATED).

Common random numbers: within an experiment every policy sees the same days, the same realized
demand (historical counts x the shock factor), the same forecast scenarios (seeded by hour, not by
policy) and the same starting fleet distribution. Days are the replication unit for intervals.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.config import OptimizationConfig, Settings
from metropulse.contracts import check
from metropulse.features import nanmedian_frames, wide
from metropulse.fleet import Arcs, HourInputs, Params, make_policies, simulate_day
from metropulse.fleet_report import write_fleet_report
from metropulse.od import Network, load_network, require_optimization
from metropulse.ops import log, run_metadata, write_json
from metropulse.warehouse import N_ZONES

ORACLE_NOTE = ("oracle_hindsight solves the same hourly LP with the realized demand: an unattainable hindsight "
               "benchmark for the simulation objective (unmet penalty + repositioning cost), not a policy "
               "and not a bound on every individual metric")  # fmt: skip
MAIN_BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]


def out_dir(settings: Settings) -> Path:
    d = settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "fleet"
    d.mkdir(parents=True, exist_ok=True)
    return d


class Inputs:
    """Demand, forecasts and calibration errors, all derived from the historical panel."""

    def __init__(
        self, panel: pd.DataFrame, opt: OptimizationConfig, net: Network, seed: int
    ) -> None:
        y = wide(panel, "trips")  # same pivot (status-masked) as the forecasting features
        self.y = y.reindex(columns=range(1, N_ZONES + 1))
        self.covered = self.y.columns.isin(y.columns)  # zones absent from the panel have no demand
        self.f = nanmedian_frames(
            [self.y.shift(168 * k) for k in range(1, 5)]
        )  # 4-week same-hour median
        self.opt, self.net, self.seed = opt, net, seed
        start = pd.Timestamp(opt.eval_start)
        calib = (self.y.index >= start - np.timedelta64(7 * opt.calibration_weeks, "D")) & (
            self.y.index < start
        )
        yc, fc = self.y[calib], self.f[calib]
        ratio = ((yc + 1) / (fc + 1)).fillna(1.0)
        self.ratio = ratio.to_numpy()
        idx = pd.DatetimeIndex(ratio.index)
        self.ratio_hod = idx.hour.to_numpy()
        self.ratio_weekend = idx.dayofweek.to_numpy() >= 5
        mean_demand = yc.mean().fillna(0).to_numpy()
        self.share = mean_demand / mean_demand.sum()
        c = net.trips_per_vehicle_hour
        self.base_fleet = float(yc.sum(axis=1).mean() / c)  # vehicles to serve the mean hour
        self.low_volume = mean_demand < opt.low_volume_threshold
        peak = fc.max().fillna(0).to_numpy()
        self.zone_cap = np.maximum(opt.zone_capacity_multiple * peak / c, 1.0)
        self.calib_window = (str((start - np.timedelta64(7 * opt.calibration_weeks, "D")).date()),
                             str((start - np.timedelta64(1, "D")).date()))  # fmt: skip

    def scenarios(self, hour: pd.Timestamp, forecast: np.ndarray, n: int) -> np.ndarray:
        """Joint scenarios: whole-city error vectors from calibration hours with the same hour of
        day and day type, so cross-zone correlation is kept. Seeded by the hour (CRN)."""
        rng = np.random.default_rng([self.seed, int(hour.timestamp())])
        pool = np.flatnonzero(
            (self.ratio_hod == hour.hour) & (self.ratio_weekend == (hour.dayofweek >= 5))
        )
        pick = rng.choice(pool, size=n, replace=len(pool) < n)
        scen: np.ndarray = np.maximum((forecast[None] + 1) * self.ratio[pick] - 1, 0.0)
        return scen

    def day(self, day: pd.Timestamp, fleet: float, shock: float, n_scen: int) -> list[HourInputs]:
        out = []
        for h in pd.date_range(day, periods=24, freq="h"):
            f = np.nan_to_num(self.f.loc[h].to_numpy(dtype=float), nan=0.0)
            row = self.y.loc[h].to_numpy(dtype=float)
            if np.isnan(row[self.covered]).any():  # missing/DST hour: refuse, don't score as zero
                raise ValueError(
                    f"evaluation hour {h} has no usable data; choose another eval window"
                )
            realized = np.nan_to_num(row, nan=0.0) * shock
            out.append(
                HourInputs(h.hour, f, self.scenarios(h, f, n_scen), realized, fleet * self.share)
            )
        return out


def run_experiment(inputs: Inputs, days: list[pd.Timestamp], fleet_mult: float, cost: float,
                   rho: float, shock: float, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    opt, net = inputs.opt, inputs.net
    fleet = fleet_mult * inputs.base_fleet
    p = Params(fleet, cost, opt.unmet_penalty, opt.min_service_penalty, opt.max_reposition_minutes)
    arcs = Arcs.build(net, opt.max_reposition_minutes)
    policies = make_policies(
        arcs, net.trips_per_vehicle_hour, p, inputs.zone_cap, rho, inputs.low_volume
    )
    rows, diag_rows = [], []
    start_state = fleet * inputs.share
    for day in days:
        hours = inputs.day(day, fleet, shock, opt.scenarios)  # identical for every policy
        for name, policy in policies.items():
            t0 = time.perf_counter()
            res = simulate_day(policy, hours, start_state, net, arcs, p, rho, inputs.low_volume)
            wall = time.perf_counter() - t0
            rows.append({"experiment": label, "policy": name, "day": str(day.date()),
                         "fleet": fleet, "fleet_multiplier": fleet_mult, "cost_per_minute": cost,
                         "min_service_ratio": rho, "demand_shock": shock, "wall_seconds": wall,
                         **day_metrics(res, net, p, inputs.low_volume)})  # fmt: skip
            for hi, d in enumerate(res["diagnostics"]):
                diag_rows.append(
                    {"experiment": label, "policy": name, "day": str(day.date()), "hour": hi, **d}
                )
    return pd.DataFrame(rows), pd.DataFrame(diag_rows)


def _rate(served: np.ndarray, demand: np.ndarray) -> float:
    """Share of demand served; undefined (NaN) when there was no demand, never "0% served"."""
    d = float(demand.sum())
    return float(served.sum()) / d if d > 0 else float("nan")


def day_metrics(
    res: dict[str, Any], net: Network, p: Params, low_volume: np.ndarray
) -> dict[str, float]:
    served, demand = res["served"], res["demand"]
    rates = {}
    for b in MAIN_BOROUGHS:
        m = net.borough == b
        rates[f"service_rate_{b.lower().replace(' ', '_')}"] = _rate(served[m], demand[m])
    diags = res["diagnostics"]
    finite = [v for v in rates.values() if np.isfinite(v)]
    return {
        "demand": float(demand.sum()),
        "served": float(served.sum()),
        "unmet": float(demand.sum() - served.sum()),
        "unmet_rate": float(1 - served.sum() / max(demand.sum(), 1e-9)),
        "utilization": float(served.sum() / (net.trips_per_vehicle_hour * p.fleet * res["hours"])),
        "repositioning_cost": res["repositioning_cost"],
        "repositioned_vehicles": res["repositioned_vehicles"],
        "repositioning_minutes": res["repositioning_minutes"],
        "min_service_violations": float(res["min_service_violations"]),
        "low_volume_service_rate": _rate(served[low_volume], demand[low_volume]),
        **rates,
        "borough_disparity": float(max(finite) - min(finite)) if finite else float("nan"),
        "solver_seconds": float(
            sum(d.get("build_seconds", 0) + d.get("solve_seconds", 0) for d in diags)
        ),
        "non_optimal_solves": float(sum(d.get("status") not in ("optimal", "none") for d in diags)),
    }


def intervals(
    df: pd.DataFrame, metrics: list[str], reference: str, reps: int, seed: int
) -> pd.DataFrame:
    """Per policy: mean and 95% bootstrap interval over days; paired difference vs `reference`
    (same days, same demand) with its own interval."""
    rng = np.random.default_rng(seed)
    days = sorted(df["day"].unique())
    idx = rng.integers(0, len(days), size=(reps, len(days)))
    rows = []
    for (exp, pol), part in df.groupby(["experiment", "policy"]):
        ref = df[(df["experiment"] == exp) & (df["policy"] == reference)].set_index("day")
        cur = part.set_index("day").reindex(days)
        for m in metrics:
            v = cur[m].to_numpy(float)
            d = v - ref.reindex(days)[m].to_numpy(float)
            boot, dboot = v[idx].mean(axis=1), d[idx].mean(axis=1)
            rows.append({"experiment": exp, "policy": pol, "metric": m, "mean": float(v.mean()),
                         "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
                         f"diff_vs_{reference}": float(d.mean()),
                         "diff_ci_low": float(np.quantile(dboot, 0.025)),
                         "diff_ci_high": float(np.quantile(dboot, 0.975)), "days": len(days)})  # fmt: skip
    return pd.DataFrame(rows)


METRICS = ["unmet_rate", "unmet", "utilization", "repositioning_cost", "repositioned_vehicles",
           "min_service_violations", "low_volume_service_rate", "borough_disparity", "solver_seconds",
           *[f"service_rate_{b.lower().replace(' ', '_')}" for b in MAIN_BOROUGHS]]  # fmt: skip


def run_fleet_study(settings: Settings, include_sensitivity: bool = True) -> dict[str, Any]:
    opt = require_optimization(settings)
    run_info = run_metadata(settings)  # at the start: describes the code that ran, not its outputs
    gold = settings.paths.data_dir / "gold" / settings.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    zones = pd.read_parquet(check("zones", gold / "zones.parquet"))
    net = load_network(settings, zones)
    inputs = Inputs(panel, opt, net, settings.seed)
    out = out_dir(settings)
    days = [pd.Timestamp(opt.eval_start) + np.timedelta64(i, "D") for i in range(opt.eval_days)]
    base = dict(fleet_mult=opt.fleet_multiplier, cost=opt.reposition_cost_per_minute,
                rho=opt.min_service_ratio, shock=1.0)  # fmt: skip
    t0 = time.perf_counter()
    res, diag = run_experiment(inputs, days, label="base", **base)
    frames, diags = [res], [diag]
    if include_sensitivity:
        sdays = days[: opt.sensitivity_days]
        grid = ([("fleet_mult", v) for v in opt.fleet_multiplier_grid]
                + [("cost", v) for v in opt.reposition_cost_grid]
                + [("rho", v) for v in opt.min_service_grid]
                + [("shock", v) for v in opt.demand_shock_grid])  # fmt: skip
        for key, val in grid:
            cfg = {**base, key: val}
            if cfg == base:
                continue  # the base case is already run on these days
            r, d = run_experiment(inputs, sdays, label=f"{key}={val}", **cfg)
            frames.append(r)
            diags.append(d)
        # Base case restricted to the sensitivity days: same simulations, relabeled (deterministic).
        keep = {str(d.date()) for d in sdays}
        frames.append(res[res["day"].isin(keep)].assign(experiment="base_sensitivity_days"))
    results = pd.concat(frames, ignore_index=True)
    diag_all = pd.concat(diags, ignore_index=True)
    results.to_csv(out / "policy_days.csv", index=False)
    ints = pd.concat([intervals(results[results["experiment"] == e], METRICS, "point_forecast_opt", 2000, settings.seed)
                      for e in results["experiment"].unique()], ignore_index=True)  # fmt: skip
    ints.to_csv(out / "policy_intervals.csv", index=False)
    diag_summary = diag_all.groupby(["experiment", "policy"]).agg(
        solves=("status", "size"), optimal=("status", lambda s: int((s == "optimal").sum())),
        mean_variables=("variables", "mean"), mean_constraints=("constraints", "mean"),
        mean_iterations=("iterations", "mean"), mean_build_s=("build_seconds", "mean"),
        mean_solve_s=("solve_seconds", "mean"), max_solve_s=("solve_seconds", "max"),
        hours_with_min_service_slack=("min_service_slack", lambda s: int((s > 1e-6).sum())),
    ).reset_index()  # fmt: skip
    diag_summary.to_csv(out / "solver_diagnostics.csv", index=False)
    meta = {
        "provenance": "synthetic",
        "note": "Simulated scenarios on historical demand patterns. Not real wait times, costs, or causal effects.",
        "oracle": ORACLE_NOTE,
        "assumptions": opt.model_dump(mode="json"),
        "derived": {"trips_per_vehicle_hour": net.trips_per_vehicle_hour, "base_fleet": inputs.base_fleet,
                    "low_volume_zones": int(inputs.low_volume.sum()), "repositioning_arcs": len(Arcs.build(net, opt.max_reposition_minutes).src),
                    "calibration_window": inputs.calib_window,
                    "eval_days": [str(d.date()) for d in days]},
        "runtime_seconds": round(time.perf_counter() - t0, 1),
        "seed": settings.seed,
    }  # fmt: skip
    meta["run"] = run_info
    write_json(out / "run.json", meta)
    log(
        "fleet.simulated", profile=settings.profile, days=len(days), seconds=meta["runtime_seconds"]
    )
    write_fleet_report(settings, ints, diag_summary, meta)
    return meta


# ---------------------------------------------------------------- multi-window study (SIMULATED)

WINDOW_METRICS = ["unmet_rate", "repositioning_cost", "low_volume_service_rate", "borough_disparity",
                  "min_service_violations", "utilization"]  # fmt: skip


def _day_labels(results: pd.DataFrame) -> pd.DataFrame:
    """Day type (weekday / weekend / holiday, holiday = federal holiday +-1 day) and a demand
    regime: the tercile of the day's demand among all base-case days in the study."""
    from metropulse.features import us_federal_holidays

    d = pd.to_datetime(results["day"])
    hol = {h + pd.Timedelta(days=k) for y in d.dt.year.unique() for h in us_federal_holidays(int(y))
           for k in (-1, 0, 1)}  # fmt: skip
    kind = np.where(
        d.dt.date.isin(hol), "holiday", np.where(d.dt.dayofweek >= 5, "weekend", "weekday")
    )
    base = (
        results[results["experiment"] == "base"].drop_duplicates("day").set_index("day")["demand"]
    )
    cuts = base.quantile([1 / 3, 2 / 3]).to_numpy()
    regime = pd.cut(base, [-np.inf, cuts[0], cuts[1], np.inf], labels=["low", "mid", "high"])
    return results.assign(day_type=kind, demand_regime=results["day"].map(regime).astype(str))


def run_fleet_windows(settings: Settings) -> dict[str, Any]:
    """The five policies over every configured window, plus the supply / geographic-service /
    cost sensitivity grid on the windows named in `window_sensitivity`. SIMULATED throughout."""
    opt = require_optimization(settings)
    run_info = run_metadata(settings)
    if not opt.windows:
        raise ValueError(f"profile {settings.profile!r} defines no optimization.windows")
    gold = settings.paths.data_dir / "gold" / settings.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    net = load_network(settings, pd.read_parquet(check("zones", gold / "zones.parquet")))
    out = (
        settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "fleet_windows"
    )
    out.mkdir(parents=True, exist_ok=True)
    base = dict(fleet_mult=opt.fleet_multiplier, cost=opt.reposition_cost_per_minute,
                rho=opt.min_service_ratio, shock=1.0)  # fmt: skip
    t0 = time.perf_counter()
    frames, windows_meta = [], []
    for w in opt.windows:
        inputs = Inputs(
            panel,
            opt.model_copy(update={"eval_start": w.start, "eval_days": w.days}),
            net,
            settings.seed,
        )
        days = [pd.Timestamp(w.start) + np.timedelta64(i, "D") for i in range(w.days)]
        res, _ = run_experiment(inputs, days, label="base", **base)
        frames.append(res.assign(window=w.name))
        windows_meta.append({"window": w.name, "days": [str(d.date()) for d in days],
                             "calibration_window": inputs.calib_window, "base_fleet": inputs.base_fleet,
                             "low_volume_zones": int(inputs.low_volume.sum())})  # fmt: skip
        log("fleet.window", window=w.name, days=w.days, seconds=round(time.perf_counter() - t0, 1))
        if w.name in opt.window_sensitivity:
            sdays = days[: opt.window_sensitivity_days]
            grid = ([("fleet_mult", v) for v in opt.fleet_multiplier_grid]
                    + [("cost", v) for v in opt.reposition_cost_grid]
                    + [("rho", v) for v in opt.min_service_grid])  # fmt: skip
            for key, val in grid:
                cfg = {**base, key: val}
                if cfg != base:
                    r, _ = run_experiment(inputs, sdays, label=f"{key}={val}", **cfg)
                    frames.append(r.assign(window=w.name))
            keep = {str(d.date()) for d in sdays}
            frames.append(
                res[res["day"].isin(keep)].assign(experiment="base_sensitivity_days", window=w.name)
            )
    results = _day_labels(pd.concat(frames, ignore_index=True))
    results.to_csv(out / "policy_days.csv", index=False)
    b = results[results["experiment"] == "base"]
    groups = [("all windows", "all", b)]
    groups += [("window", str(w), part) for w, part in b.groupby("window", sort=False)]
    groups += [("day type", str(k), part) for k, part in b.groupby("day_type")]
    groups += [("demand regime", str(k), part) for k, part in b.groupby("demand_regime")]
    ints = [intervals(part, WINDOW_METRICS, "point_forecast_opt", 2000, settings.seed).assign(group=g, value=v)
            for g, v, part in groups]  # fmt: skip
    sens = results[results["experiment"] != "base"]
    ints += [intervals(part, WINDOW_METRICS, "point_forecast_opt", 2000, settings.seed).assign(group="sensitivity", value=w)
             for w, part in sens.groupby("window")]  # fmt: skip
    table = pd.concat(ints, ignore_index=True)
    table.to_csv(out / "policy_intervals.csv", index=False)
    meta = {"provenance": "synthetic",
            "note": "SIMULATED: assumed supply, costs and capacities on historical completed-trip demand. "
                    "Not observed outcomes, savings, or causal effects.",
            "oracle": ORACLE_NOTE, "assumptions": opt.model_dump(mode="json"), "windows": windows_meta,
            "runtime_seconds": round(time.perf_counter() - t0, 1), "seed": settings.seed, "run": run_info}  # fmt: skip
    write_json(out / "run.json", meta)
    log("fleet.windows", windows=len(opt.windows), seconds=meta["runtime_seconds"])
    return meta
