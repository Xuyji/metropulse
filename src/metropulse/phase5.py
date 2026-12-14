"""Phase 5 (ADR-0017): forecast-driven fleet allocation simulations. SIMULATED throughout.

Every policy in an experiment sees the same days, realised demand (x the same shock), start
state, service requirement and scenario draws. Forecasts are the Phase 4 out-of-sample LightGBM
predictions for 2025; each plan uses only forecasts issued at or before the previous hour.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from metropulse import allocation, decision, fleet, phase4
from metropulse import probabilistic as pr
from metropulse.allocation import Planner, Risk, sparse_flows
from metropulse.config import FleetWindow, Settings
from metropulse.contracts import check
from metropulse.decision import Inputs, day_metrics
from metropulse.fleet import Arcs, HourInputs, Params, Plan, simulate_day, solve_target
from metropulse.od import Network, load_network, od_dir, require_optimization
from metropulse.ops import log
from metropulse.warehouse import N_ZONES

Vec = npt.NDArray[np.float64]
HORIZONS = (1, 6, 24)
TAUS = np.array(pr.TAUS)
CALIBRATION_WEEKS = 4
RAMP = 1e-3 * np.arange(len(TAUS))  # strictly increasing knots, so the PIT is well defined
AIRPORTS = (1, 132, 138)


@dataclass(frozen=True)
class PolicySpec:
    """One row of the ADR-0017 policy table."""

    src: str  # static | seasonal | median | lgb | box | scen | oracle
    scenarios: str = ""  # Cfg field with the scenario count ("S" or "S_mp"); "" = one
    lookahead: bool = False  # plan Cfg.H hours instead of one
    risk: str = "mean"
    recourse_moves: bool = True  # False: no repositioning after the first hour (amendment 1)


POLICIES: dict[str, PolicySpec] = {
    "static_historical": PolicySpec("static"),
    "seasonal_naive": PolicySpec("seasonal"),
    "median_4wk": PolicySpec("median"),
    "lgb_point": PolicySpec("lgb"),
    "lgb_stochastic": PolicySpec("scen", "S"),
    "lgb_robust_box": PolicySpec("box"),
    "lgb_robust_minimax": PolicySpec("scen", "S", risk="minimax"),
    "lgb_cvar": PolicySpec("scen", "S", risk="cvar"),
    "lgb_point_mp": PolicySpec("lgb", lookahead=True),
    "lgb_stochastic_mp": PolicySpec("scen", "S_mp", lookahead=True, recourse_moves=False),
    "oracle_hindsight": PolicySpec("oracle"),
    "oracle_hindsight_mp": PolicySpec("oracle", lookahead=True),
}
ORACLES = ("oracle_hindsight", "oracle_hindsight_mp")


@dataclass(frozen=True)
class Cfg:
    fleet_mult: float = 1.0
    cost: float = 0.5  # repositioning cost per vehicle-minute (scored and planned)
    plan_cost: float | None = None  # planning weight on repositioning, if different (Pareto)
    rho: float = 0.5
    shock: str = "none"
    H: int = 3
    S: int = 30
    S_mp: int = 10
    lam: float = 1.0
    alpha: float = 0.9


SHOCKS: dict[str, tuple[str | tuple[int, ...], float]] = {
    "none": ("all", 1.0), "city_up": ("all", 1.2), "city_down": ("all", 0.8),
    "manhattan_up": ("Manhattan", 1.3), "airports_up": (AIRPORTS, 1.5),
}  # fmt: skip
STRESS_WINDOWS = ("winter_2025", "summer_2025", "year_end_2025")
STRESS_DAYS = 7
CORE = ("static_historical", "median_4wk", "lgb_point", "lgb_stochastic", "lgb_robust_box",
        "lgb_cvar", "lgb_point_mp", "oracle_hindsight")  # fmt: skip


def experiments(base: Cfg) -> list[tuple[str, Cfg, tuple[str, ...]]]:
    """Pre-registered experiments: (label, config, policies). The base runs on every window;
    every other experiment on the first STRESS_DAYS days of STRESS_WINDOWS."""
    r = dataclasses.replace
    full = tuple(p for p in POLICIES if p != "lgb_stochastic_mp")
    # ~23 s per planned hour (ADR-0017 amendment 1): stress days only, analysed with the base
    out: list[tuple[str, Cfg, tuple[str, ...]]] = [
        ("base", base, full),
        ("base_mp_stochastic", base, ("lgb_stochastic_mp",)),
    ]
    out += [(f"shock={s}", r(base, shock=s), CORE) for s in SHOCKS if s != "none"]
    out += [(f"fleet_mult={v}", r(base, fleet_mult=v), CORE) for v in (0.75, 1.25)]
    out += [(f"cost={v}", r(base, cost=v), CORE) for v in (0.1, 2.0)]
    out += [(f"rho={v}", r(base, rho=v), CORE) for v in (0.0, 0.8)]
    out += [(f"H={v}", r(base, H=v), ("lgb_point_mp", "oracle_hindsight_mp"))
            for v in (2, 6)]  # fmt: skip
    out += [(f"S={v}", r(base, S=v, S_mp=v), ("lgb_stochastic", "lgb_cvar"))
            for v in (10, 60)]  # fmt: skip
    out += [(f"pareto_w={v}", r(base, plan_cost=v), ("median_4wk", "lgb_point", "lgb_stochastic", "lgb_point_mp"))
            for v in (0.1, 0.25, 1.0, 2.0, 4.0)]  # fmt: skip
    out += [(f"pareto_lam={v}", r(base, lam=v), ("lgb_cvar",)) for v in (0.0, 0.5, 2.0, 4.0)]
    out += [(f"pareto_rho={v}", r(base, rho=v), ("lgb_point", "lgb_stochastic")) for v in (0.25,)]
    return out


def horizon_for(k: int) -> int:
    """Freshest admissible forecast for hour t + k, planned at the start of t (origin t - 1)."""
    return min(h for h in HORIZONS if h >= k + 1)


# ---------------------------------------------------------------- quantile functions


def to_pit(q: npt.NDArray[np.float64], y: Vec) -> Vec:
    """Generalised PIT of y under piecewise-linear quantile functions (rows of q at TAUS),
    extended linearly beyond the outer knots."""
    qq = np.sort(q, axis=-1) + RAMP
    i = np.clip((y[..., None] > qq).sum(axis=-1), 1, len(TAUS) - 1)
    lo = np.take_along_axis(qq, (i - 1)[..., None], -1)[..., 0]
    hi = np.take_along_axis(qq, i[..., None], -1)[..., 0]
    out: Vec = TAUS[i - 1] + (y - lo) * (TAUS[i] - TAUS[i - 1]) / (hi - lo)
    return out


def from_pit(q: npt.NDArray[np.float64], v: Vec) -> Vec:
    """Inverse of to_pit, floored at zero trips."""
    qq = np.sort(q, axis=-1) + RAMP
    i = np.clip((v[..., None] > TAUS).sum(axis=-1), 1, len(TAUS) - 1)
    lo = np.take_along_axis(qq, (i - 1)[..., None], -1)[..., 0]
    hi = np.take_along_axis(qq, i[..., None], -1)[..., 0]
    out: Vec = np.maximum(lo + (v - TAUS[i - 1]) * (hi - lo) / (TAUS[i] - TAUS[i - 1]), 0.0)
    return out


# ---------------------------------------------------------------- forecasts per window


def load_predictions(settings: Settings, first: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Phase 4 point and quantile predictions with targets in [first, end)."""
    frames = []
    for m in pd.period_range(first, end - pd.Timedelta(hours=1), freq="M"):
        point = phase4.work_dir(settings) / f"point_{m}.parquet"
        quant = phase4.work_dir(settings) / f"quantiles_{m}.parquet"
        if not (point.exists() and quant.exists()):
            raise FileNotFoundError(
                f"Phase 4 predictions for {m} missing: run `phase4 --stage predict`"
            )
        p = pd.read_parquet(point, columns=["zone", "horizon", "target_time", "pred"])
        q = pd.read_parquet(quant)
        if not q.index.equals(p.index):  # both come from the same fold's test rows (phase4)
            raise ValueError(f"Phase 4 point and quantile rows for {m} do not match")
        frames.append(p.join(q))
    df = pd.concat(frames)
    return df[(df["target_time"] >= first) & (df["target_time"] < end)]


def window_span(w: FleetWindow) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(calibration start, window start, end): the end leaves a day for the longest lookahead."""
    start = pd.Timestamp(w.start)
    return (
        start - pd.Timedelta(weeks=CALIBRATION_WEEKS),
        start,
        start + pd.Timedelta(days=w.days + 1),
    )


class Forecasts:
    """Point, quantile and scenario forecasts for one window, plus its calibration PITs."""

    def __init__(self, preds: pd.DataFrame, y: pd.DataFrame, cal_start: pd.Timestamp,
                 start: pd.Timestamp, end: pd.Timestamp, seed: int,
                 covered: npt.NDArray[np.bool_]) -> None:  # fmt: skip
        self.times = pd.date_range(cal_start, end, freq="h", inclusive="left")
        self.start, self.seed = start, seed
        zones = pd.RangeIndex(1, N_ZONES + 1)
        qcols = [f"q{t}" for t in pr.TAUS]
        self.point: dict[int, Vec] = {}
        self.quant: dict[int, npt.NDArray[np.float64]] = {}
        # a calibration hour with no observed demand (a DST-overlap hour, a feed outage) has
        # nothing to calibrate against and the forecaster scores no target there; planning hours
        # always need a forecast, since the lookahead plans on it whether or not demand is observed
        observed = ~np.isnan(y.reindex(self.times).to_numpy(float)[:, covered])
        observed[self.times >= start] = True
        for h in HORIZONS:
            part = preds[preds["horizon"] == h].set_index(["target_time", "zone"])
            full = pd.MultiIndex.from_product([self.times, zones])
            part = part.reindex(full)
            gaps = part[["pred", *qcols]].isna().any(axis=1).to_numpy()
            gaps = gaps.reshape(len(self.times), N_ZONES)[:, covered] & observed
            if gaps.any():  # a missing forecast must not pass for "zero trips expected"
                first = self.times[np.flatnonzero(gaps.any(axis=1))[0]]
                raise ValueError(f"no horizon-{h} forecast for zones with data at {first}")
            part = part.fillna(0.0)  # zones absent from the panel: no demand, no forecast
            self.point[h] = part["pred"].to_numpy(float).reshape(len(self.times), N_ZONES)
            self.quant[h] = (
                part[qcols].to_numpy(float).reshape(len(self.times), N_ZONES, len(qcols))
            )
        self.n_cal = int((self.times < start).sum())
        yc = y.reindex(self.times[: self.n_cal]).to_numpy(float)
        self.pit = {h: to_pit(self.quant[h][: self.n_cal], yc) for h in HORIZONS}  # NaN where y is
        self.v90 = {
            h: np.nan_to_num(np.nanquantile(self.pit[h], 0.9, axis=0), nan=0.9) for h in HORIZONS
        }
        cal = self.times[: self.n_cal]
        self.cal_hod, self.cal_weekend = cal.hour.to_numpy(), cal.dayofweek.to_numpy() >= 5

    def idx(self, t: pd.Timestamp) -> int:
        return int((t - self.times[0]) / pd.Timedelta(hours=1))

    def lgb(self, t: pd.Timestamp, n_h: int) -> npt.NDArray[np.float64]:
        i = self.idx(t)
        return np.stack([self.point[horizon_for(k)][i + k] for k in range(n_h)])[None]

    def box(self, t: pd.Timestamp, n_h: int) -> npt.NDArray[np.float64]:
        i = self.idx(t)
        return np.stack([from_pit(self.quant[horizon_for(k)][i + k], self.v90[horizon_for(k)])
                         for k in range(n_h)])[None]  # fmt: skip

    def scenarios(self, t: pd.Timestamp, n_h: int, n_s: int) -> npt.NDArray[np.float64]:
        """Empirical-copula paths: PIT vectors of n_s calibration hours with t's hour of day and
        day type, and of the hours after them, mapped through the current quantile functions."""
        rng = np.random.default_rng([self.seed, int(t.timestamp())])  # by hour: CRN
        pool = np.flatnonzero((self.cal_hod == t.hour) & (self.cal_weekend == (t.dayofweek >= 5))
                              & (np.arange(self.n_cal) + n_h <= self.n_cal))  # fmt: skip
        anchors = rng.choice(pool, size=n_s, replace=len(pool) < n_s)
        i = self.idx(t)
        out = np.empty((n_s, n_h, N_ZONES))
        for k in range(n_h):
            h = horizon_for(k)
            v = np.nan_to_num(self.pit[h][anchors + k], nan=0.5)  # unusable hour: median
            out[:, k] = from_pit(np.broadcast_to(self.quant[h][i + k], (*v.shape, len(TAUS))), v)
        return out


# ---------------------------------------------------------------- policies


@dataclass(frozen=True)
class Step(HourInputs):
    time: pd.Timestamp


Demand = Callable[[pd.Timestamp, int, int], npt.NDArray[np.float64]]


class LPPolicy:
    def __init__(self, planner: Planner, demand: Demand, n_s: int, n_h: int, risk: Risk,
                 requirement: Callable[[pd.Timestamp, int], Vec], zone_cap: Vec,
                 recourse_moves: bool = True) -> None:  # fmt: skip
        self.planner, self.demand, self.n_s, self.n_h, self.risk = planner, demand, n_s, n_h, risk
        self.recourse_moves = recourse_moves
        self.requirement, self.zone_cap = requirement, zone_cap

    def __call__(self, x: Vec, h: HourInputs) -> Plan:
        assert isinstance(h, Step)
        d = self.demand(h.time, self.n_h, self.n_s)
        hods = [(h.hod + k) % 24 for k in range(self.n_h)]
        plan = self.planner.solve(
            x, d, self.requirement(h.time, self.n_h), hods, self.risk, self.recourse_moves
        )
        plan.diagnostics["forecast_mae"] = float(np.abs(d[:, 0].mean(axis=0) - h.realized).mean())
        plan.diagnostics["capacity_violations"] = _cap_violations(plan, x, self.zone_cap)
        return plan


def _cap_violations(plan: Plan, x: Vec, zone_cap: Vec) -> int:
    """Zones staged above max(capacity, vehicles already there): the hard staging rule."""
    return int((plan.staged > np.maximum(zone_cap, x) + 1e-6).sum())


class Window:
    """Everything one window's simulations share: inputs, network, forecasts, realised demand."""

    def __init__(
        self, settings: Settings, panel: pd.DataFrame, net: Network, w: FleetWindow,
        preds: pd.DataFrame | None = None,
    ) -> None:  # fmt: skip
        """`preds`: point and quantile forecasts to use instead of Phase 4's (the 2026 replay)."""
        opt = require_optimization(settings)
        self.settings, self.net, self.w = settings, net, w
        self.inputs = Inputs(panel, opt.model_copy(update={"eval_start": w.start, "eval_days": w.days,
                                                           "calibration_weeks": CALIBRATION_WEEKS}),
                             net, settings.seed)  # fmt: skip
        cal, start, end = window_span(w)
        self.days = [start + pd.Timedelta(days=i) for i in range(w.days)]
        if preds is None:
            preds = load_predictions(settings, cal, end)
        else:
            preds = preds[(preds["target_time"] >= cal) & (preds["target_time"] < end)]
        self.fc = Forecasts(preds, self.inputs.y, cal, start, end,
                            settings.seed, self.inputs.covered)  # fmt: skip
        self.y = np.nan_to_num(self.inputs.y.reindex(self.fc.times).to_numpy(float), nan=0.0)
        self.f_med = np.nan_to_num(self.inputs.f.reindex(self.fc.times).to_numpy(float), nan=0.0)
        self.f_seas = np.nan_to_num(
            self.inputs.y.shift(168).reindex(self.fc.times).to_numpy(float), nan=0.0
        )

    def shock_factor(self, name: str) -> Vec:
        where, mult = SHOCKS[name]
        if where == "all":
            m = np.ones(N_ZONES, bool)
        elif isinstance(where, str):
            m = self.net.borough == where
        else:
            m = np.isin(np.arange(1, N_ZONES + 1), where)
        return np.where(m, mult, 1.0)

    def policies(
        self, cfg: Cfg, names: tuple[str, ...], factor: Vec
    ) -> dict[str, Callable[[Vec, HourInputs], Plan]]:
        opt = require_optimization(self.settings)
        fleet = cfg.fleet_mult * self.inputs.base_fleet
        plan_p = Params(fleet, cfg.cost if cfg.plan_cost is None else cfg.plan_cost, opt.unmet_penalty,
                        opt.min_service_penalty, opt.max_reposition_minutes)  # fmt: skip
        c = self.net.trips_per_vehicle_hour
        arcs = Arcs.build(self.net, opt.max_reposition_minutes)
        planner = Planner(arcs, c, plan_p, self.inputs.zone_cap, sparse_flows(self.net.flow))
        fc, low = self.fc, self.inputs.low_volume

        def series(mat: Vec, scale: Vec | None = None) -> Demand:
            def get(t: pd.Timestamp, n_h: int, n_s: int) -> npt.NDArray[np.float64]:
                i = fc.idx(t)
                block = mat[i : i + n_h] if scale is None else mat[i : i + n_h] * scale
                return block[None]

            return get

        sources: dict[str, Demand] = {
            "seasonal": series(self.f_seas), "median": series(self.f_med),
            "lgb": lambda t, n_h, n_s: fc.lgb(t, n_h), "box": lambda t, n_h, n_s: fc.box(t, n_h),
            "scen": fc.scenarios, "oracle": series(self.y, factor),
        }  # fmt: skip

        def requirement(t: pd.Timestamp, n_h: int) -> Vec:
            i = fc.idx(t)
            req: Vec = np.where(low, cfg.rho * self.f_med[i : i + n_h], 0.0)
            return req

        out: dict[str, Callable[[Vec, HourInputs], Plan]] = {}
        for name in names:
            spec = POLICIES[name]
            if spec.src == "static":
                out[name] = self._static(arcs, c, plan_p)
                continue
            n_s = int(getattr(cfg, spec.scenarios)) if spec.scenarios else 1
            n_h = cfg.H if spec.lookahead else 1
            risk = Risk(spec.risk, cfg.alpha, cfg.lam)
            out[name] = LPPolicy(planner, sources[spec.src], n_s, n_h, risk, requirement,
                                 self.inputs.zone_cap, spec.recourse_moves)  # fmt: skip
        return out

    def _static(self, arcs: Arcs, c: float, p: Params) -> Callable[[Vec, HourInputs], Plan]:
        def run(x: Vec, h: HourInputs) -> Plan:
            plan = solve_target(x, h.static_target, arcs, c, p)
            plan.diagnostics.update(solver="glop", forecast_mae=float("nan"),
                                    capacity_violations=_cap_violations(plan, x, self.inputs.zone_cap))  # fmt: skip
            return plan

        return run

    def steps(self, day: pd.Timestamp, cfg: Cfg, factor: Vec) -> list[HourInputs]:
        fleet = cfg.fleet_mult * self.inputs.base_fleet
        hours = self.inputs.day(day, fleet, 1.0, 1)  # refuses hours without usable data
        return [Step(h.hod, h.forecast, h.scenarios, h.realized * factor, h.static_target, t)
                for h, t in zip(hours, pd.date_range(day, periods=24, freq="h"), strict=True)]  # fmt: skip


def simulate(win: Window, cfg: Cfg, names: tuple[str, ...], days: list[pd.Timestamp],
             label: str) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Per policy-day metrics and per policy-hour unmet demand, on identical inputs."""
    opt = require_optimization(win.settings)
    factor = win.shock_factor(cfg.shock)
    fleet = cfg.fleet_mult * win.inputs.base_fleet
    score_p = Params(
        fleet, cfg.cost, opt.unmet_penalty, opt.min_service_penalty, opt.max_reposition_minutes
    )
    policies = win.policies(cfg, names, factor)
    start = fleet * win.inputs.share
    arcs = Arcs.build(win.net, opt.max_reposition_minutes)
    rows, hourly = [], []
    for day in days:
        steps = win.steps(day, cfg, factor)
        for name, policy in policies.items():
            t0 = time.perf_counter()
            res = simulate_day(policy, steps, start, win.net, arcs, score_p, cfg.rho, win.inputs.low_volume, record=True)  # fmt: skip
            diags = res["diagnostics"]
            solve = [d.get("build_seconds", 0) + d.get("solve_seconds", 0) for d in diags]
            m = day_metrics(res, win.net, score_p, win.inputs.low_volume)
            unmet_h = [
                float(s.realized.sum() - q.sum())
                for s, q in zip(steps, res["served_by_hour"], strict=True)
            ]
            rows.append({"experiment": label, "window": win.w.name, "policy": name, "day": str(day.date()),
                         **{k: v for k, v in dataclasses.asdict(cfg).items()}, "fleet": fleet, **m,
                         "total_cost": opt.unmet_penalty * m["unmet"] + m["repositioning_cost"],
                         "forecast_mae": float(np.mean([d["forecast_mae"] for d in diags])),
                         "capacity_violations": float(sum(d["capacity_violations"] for d in diags)),
                         # per planned hour, LP build included
                         "solve_seconds_mean": float(np.mean(solve)), "solve_seconds_max": float(np.max(solve)),
                         "variables_mean": float(np.mean([d["variables"] for d in diags])),
                         "unmet_hour_max": float(max(unmet_h)), "wall_seconds": time.perf_counter() - t0})  # fmt: skip
            hourly += [{"experiment": label, "window": win.w.name, "policy": name, "day": str(day.date()),
                        "hour": k, "unmet": u} for k, u in enumerate(unmet_h)]  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(hourly)


# ---------------------------------------------------------------- runner


def sim_dir(settings: Settings) -> Path:
    # METROPULSE_PHASE5_SIM_DIR: a scratch cache for benchmarks (ADR-0019 E9), so timing runs
    # never touch or reuse the real simulation results
    override = os.environ.get("METROPULSE_PHASE5_SIM_DIR")
    d = (
        Path(override)
        if override
        else settings.paths.data_dir / "gold" / settings.profile / "phase5"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def base_cfg(settings: Settings) -> Cfg:
    opt = require_optimization(settings)
    return Cfg(fleet_mult=opt.fleet_multiplier, cost=opt.reposition_cost_per_minute,
               rho=opt.min_service_ratio)  # fmt: skip


def tasks(settings: Settings) -> list[tuple[str, str]]:
    """(experiment, window) pairs; each is cached on its own so a stopped run resumes."""
    opt = require_optimization(settings)
    names = [w.name for w in opt.windows]
    if missing := set(STRESS_WINDOWS) - set(names):
        raise ValueError(f"optimization.windows lacks the stress windows {sorted(missing)}")
    out = []
    for label, _, _ in experiments(base_cfg(settings)):
        out += [(label, w) for w in (names if label == "base" else STRESS_WINDOWS)]
    return out


def _stat(path: Path) -> list[Any]:
    st = path.stat() if path.exists() else None
    return [path.name, st.st_size if st else None, st.st_mtime_ns if st else None]


def fingerprint(settings: Settings, label: str, window: str) -> str:
    """Everything a cached task depends on: its configuration and policies, the profile's
    optimization block, the input files (panel, OD flows, Phase 4 forecasts by size and
    modification time) and the optimizer and simulator code."""
    opt = require_optimization(settings)
    cfg, names = {lab: (c, n) for lab, c, n in experiments(base_cfg(settings))}[label]
    w = next(x for x in opt.windows if x.name == window)
    cal, _, end = window_span(w)
    gold = settings.paths.data_dir / "gold" / settings.profile
    files = [_stat(gold / "panel.parquet")] + [_stat(f) for f in sorted(od_dir(settings).glob("*"))]
    for m in pd.period_range(cal, end - pd.Timedelta(hours=1), freq="M"):
        files += [
            _stat(phase4.work_dir(settings) / f"{kind}_{m}.parquet")
            for kind in ("point", "quantiles")
        ]
    sources = (allocation.__file__, fleet.__file__, decision.__file__, __file__)
    code = [hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sources if f]
    payload = {"label": label, "window": w.model_dump(mode="json"), "cfg": dataclasses.asdict(cfg),
               "policies": list(names), "optimization": opt.model_dump(mode="json"),
               "dev_end": str(settings.research.dev_end) if settings.research else None,
               "files": files, "code": code}  # fmt: skip
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def task_file(settings: Settings, label: str, window: str, kind: str) -> Path:
    """kind: "parquet" (policy-days), "hourly.parquet" or "json" (completion marker). Labels
    contain dots ("rho=0.8"), so names are built here, never with Path.with_suffix."""
    return sim_dir(settings) / f"{label}__{window}.{kind}"


def is_current(settings: Settings, label: str, window: str) -> bool:
    marker = task_file(settings, label, window, "json")
    if not (marker.exists() and task_file(settings, label, window, "parquet").exists()):
        return False
    return bool(
        json.loads(marker.read_text("utf-8"))["fingerprint"] == fingerprint(settings, label, window)
    )


def run_task(settings: Settings, label: str, window: str) -> Path:
    path = task_file(settings, label, window, "parquet")
    if is_current(settings, label, window):
        return path
    opt = require_optimization(settings)
    gold = settings.paths.data_dir / "gold" / settings.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    if settings.research is not None:  # the holdout after dev_end is never loaded (ADR-0013)
        panel = panel[
            panel["hour"] < pd.Timestamp(settings.research.dev_end) + pd.Timedelta(days=1)
        ]
    net = load_network(settings, pd.read_parquet(check("zones", gold / "zones.parquet")))
    w = next(x for x in opt.windows if x.name == window)
    win = Window(settings, panel, net, w)
    cfg, names = {lab: (c, n) for lab, c, n in experiments(base_cfg(settings))}[label]
    days = win.days if label == "base" else win.days[:STRESS_DAYS]
    t0 = time.perf_counter()
    rows, hourly = simulate(win, cfg, names, days, label)
    hourly.to_parquet(task_file(settings, label, window, "hourly.parquet"), index=False)
    rows.to_parquet(path, index=False)
    marker = {
        "fingerprint": fingerprint(settings, label, window),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    task_file(settings, label, window, "json").write_text(
        json.dumps(marker), encoding="utf-8"
    )  # last: task complete
    log("phase5.task", experiment=label, window=window, days=len(days),
        seconds=round(time.perf_counter() - t0, 1))  # fmt: skip
    return path


def run_simulations(settings: Settings, jobs: int = 1,
                    only: list[tuple[str, str]] | None = None) -> dict[str, Any]:  # fmt: skip
    """Run every (experiment, window) task not already current; `only` restricts the set."""
    todo = [t for t in (only or tasks(settings)) if not is_current(settings, *t)]
    if jobs <= 1:
        for label, window in todo:
            run_task(settings, label, window)
    else:
        with ProcessPoolExecutor(jobs) as ex:
            for f in [ex.submit(run_task, settings, label, window) for label, window in todo]:
                f.result()
    return {"tasks": len(tasks(settings)), "ran": len(todo)}


def load_results(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    todo = tasks(settings)
    if stale := [f"{lab}__{w}" for lab, w in todo if not is_current(settings, lab, w)]:
        raise FileNotFoundError(f"{len(stale)} Phase 5 simulations missing or stale (inputs, "
                                f"settings or code changed), e.g. {stale[0]}: rerun --stage simulate")  # fmt: skip
    rows = pd.concat([pd.read_parquet(task_file(settings, lab, w, "parquet")) for lab, w in todo],
                     ignore_index=True)  # fmt: skip
    hourly = pd.concat([pd.read_parquet(task_file(settings, lab, w, "hourly.parquet")) for lab, w in todo],
                       ignore_index=True)  # fmt: skip
    return rows, hourly
