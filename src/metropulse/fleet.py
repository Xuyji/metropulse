"""Hypothetical fleet allocation: LP formulations (OR-Tools GLOP), policies, and a fluid simulator.

SIMULATED. Supply, costs and capacities are assumptions (config `optimization:`); demand is the
historical completed-trip count, itself a lower bound on true demand. Nothing here estimates real
NYC wait times, real costs, or causal effects. Formulation: docs/optimization.md.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

# OR-Tools' SWIG bindings warn while initialising; under `-W error` that exception inside native
# module setup crashes the interpreter (observed with ortools 9.15 on Windows).
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ortools.linear_solver import pywraplp

from metropulse.od import Matrix, Network

Vec = npt.NDArray[np.float64]
STATUS = {pywraplp.Solver.OPTIMAL: "optimal", pywraplp.Solver.FEASIBLE: "feasible",
          pywraplp.Solver.INFEASIBLE: "infeasible", pywraplp.Solver.UNBOUNDED: "unbounded",
          pywraplp.Solver.ABNORMAL: "abnormal", pywraplp.Solver.NOT_SOLVED: "not_solved"}  # fmt: skip


@dataclass(frozen=True)
class Params:
    fleet: float
    cost_per_minute: float
    unmet_penalty: float
    min_service_penalty: float
    max_reposition_minutes: float


@dataclass(frozen=True)
class Arcs:
    """Repositioning arcs i -> j (i != j): observed pairs no longer than max_reposition_minutes."""

    src: npt.NDArray[np.int64]
    dst: npt.NDArray[np.int64]
    minutes: Vec

    @staticmethod
    def build(net: Network, max_minutes: float) -> Arcs:
        ok = net.observed & (net.travel_minutes <= max_minutes)
        np.fill_diagonal(ok, False)
        i, j = np.nonzero(ok)
        return Arcs(i, j, net.travel_minutes[i, j])


@dataclass
class Plan:
    moves: Vec  # vehicles per arc
    capacity: Vec  # effective trip capacity per zone this hour
    staged: Vec  # vehicles per zone after repositioning
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _apply(state: Vec, arcs: Arcs, moves: Vec, c: float) -> tuple[Vec, Vec]:
    """Staged vehicles and effective capacity. A vehicle repositioned over m minutes serves only
    the remaining (60 - m) minutes of the hour."""
    z = len(state)
    out = np.bincount(arcs.src, weights=moves, minlength=z)
    into = np.bincount(arcs.dst, weights=moves, minlength=z)
    into_eff = np.bincount(arcs.dst, weights=moves * (1 - arcs.minutes / 60), minlength=z)
    staged = state - out + into
    return staged, c * (state - out + into_eff)


def solve_allocation(state: Vec, scenarios: Matrix, arcs: Arcs, c: float, p: Params,
                     zone_cap: Vec, min_service: Vec) -> Plan:  # fmt: skip
    """Two-stage scenario LP (sample average approximation). First stage: moves r_a >= 0.
    Second stage per scenario s: served q_sj <= min(D_sj, k_j). Soft min service via slack e_j.

        min (1/S) sum_s sum_j u (D_sj - q_sj) + sum_a w m_a r_a + v sum_j e_j
        s.t. sum_{a out of i} r_a <= x_i                       (vehicles available)
             k_j = c (x_j - out_j + sum_{a into j} r_a (1 - m_a/60))  (conservation + capacity)
             x_j - out_j + in_j <= max(cap_j, x_j)               (zone staging capacity)
             q_sj <= k_j,  0 <= q_sj <= D_sj
             k_j + e_j >= min_service_j,  e_j >= 0
    """
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver("GLOP")
    z, n_s = len(state), scenarios.shape[0]
    inf = solver.infinity()
    r = [solver.NumVar(0, inf, "") for _ in range(len(arcs.src))]
    k = [solver.NumVar(0, inf, "") for _ in range(z)]
    e = [solver.NumVar(0, inf, "") for _ in range(z)]
    q = [[solver.NumVar(0, float(scenarios[s, j]), "") for j in range(z)] for s in range(n_s)]
    out_terms: list[list[int]] = [[] for _ in range(z)]
    in_terms: list[list[int]] = [[] for _ in range(z)]
    for a, (i, j) in enumerate(zip(arcs.src, arcs.dst, strict=True)):
        out_terms[i].append(a)
        in_terms[j].append(a)
    for i in range(z):
        out_i = solver.Sum([r[a] for a in out_terms[i]])
        solver.Add(out_i <= float(state[i]))
        into_eff = solver.Sum([r[a] * float(1 - arcs.minutes[a] / 60) for a in in_terms[i]])
        solver.Add(k[i] == c * (float(state[i]) - out_i + into_eff))
        solver.Add(float(state[i]) - out_i + solver.Sum([r[a] for a in in_terms[i]])
                   <= max(float(zone_cap[i]), float(state[i])))  # fmt: skip
        if min_service[i] > 0:
            solver.Add(k[i] + e[i] >= float(min_service[i]))
        for s in range(n_s):
            solver.Add(q[s][i] <= k[i])
    obj = solver.Objective()
    for s in range(n_s):
        for j in range(z):
            obj.SetCoefficient(q[s][j], -p.unmet_penalty / n_s)  # constant u*D dropped
    for a, var in enumerate(r):
        obj.SetCoefficient(var, p.cost_per_minute * float(arcs.minutes[a]))
    for var in e:
        obj.SetCoefficient(var, p.min_service_penalty)
    obj.SetMinimization()
    built = time.perf_counter()
    status = solver.Solve()
    moves = np.array([v.solution_value() for v in r]) if status in (0, 1) else np.zeros(len(r))
    moves = np.clip(moves, 0, None)
    staged, cap = _apply(state, arcs, _feasible(state, arcs, moves), c)
    return Plan(moves, cap, staged, {
        "status": STATUS.get(status, str(status)), "variables": solver.NumVariables(),
        "constraints": solver.NumConstraints(), "iterations": solver.iterations(),
        "objective": obj.Value() + p.unmet_penalty * float(scenarios.sum()) / n_s,
        "build_seconds": built - t0, "solve_seconds": time.perf_counter() - built,
        "min_service_slack": float(sum(v.solution_value() for v in e)) if status in (0, 1) else float("nan"),
    })  # fmt: skip


def solve_target(state: Vec, target: Vec, arcs: Arcs, c: float, p: Params) -> Plan:
    """Heuristic policies: move vehicles toward a target distribution at least cost. Shortfall
    below target is penalised at the value of a vehicle-hour (u * c), so moves stay cost-aware.

        min sum_a w m_a r_a + u c sum_j d_j
        s.t. sum_{a out of i} r_a <= x_i;  x_j - out_j + in_j + d_j >= target_j;  r, d >= 0
    """
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver("GLOP")
    z = len(state)
    inf = solver.infinity()
    r = [solver.NumVar(0, inf, "") for _ in range(len(arcs.src))]
    d = [solver.NumVar(0, inf, "") for _ in range(z)]
    out_terms: list[list[int]] = [[] for _ in range(z)]
    in_terms: list[list[int]] = [[] for _ in range(z)]
    for a, (i, j) in enumerate(zip(arcs.src, arcs.dst, strict=True)):
        out_terms[i].append(a)
        in_terms[j].append(a)
    for i in range(z):
        out_i = solver.Sum([r[a] for a in out_terms[i]])
        solver.Add(out_i <= float(state[i]))
        solver.Add(
            float(state[i]) - out_i + solver.Sum([r[a] for a in in_terms[i]]) + d[i]
            >= float(target[i])
        )
    obj = solver.Objective()
    for a, var in enumerate(r):
        obj.SetCoefficient(var, p.cost_per_minute * float(arcs.minutes[a]))
    for var in d:
        obj.SetCoefficient(var, p.unmet_penalty * c)
    obj.SetMinimization()
    built = time.perf_counter()
    status = solver.Solve()
    moves = (
        np.clip(np.array([v.solution_value() for v in r]), 0, None)
        if status in (0, 1)
        else np.zeros(len(r))
    )
    staged, cap = _apply(state, arcs, _feasible(state, arcs, moves), c)
    return Plan(moves, cap, staged, {
        "status": STATUS.get(status, str(status)), "variables": solver.NumVariables(),
        "constraints": solver.NumConstraints(), "iterations": solver.iterations(),
        "objective": obj.Value(), "build_seconds": built - t0,
        "solve_seconds": time.perf_counter() - built, "min_service_slack": float("nan"),
    })  # fmt: skip


def _feasible(state: Vec, arcs: Arcs, moves: Vec) -> Vec:
    """Scale down a zone's outgoing moves if solver round-off exceeds the vehicles available."""
    out = np.bincount(arcs.src, weights=moves, minlength=len(state))
    scale = np.where(out > state, state / np.where(out > 0, out, 1), 1.0)
    return moves * scale[arcs.src]


@dataclass(frozen=True)
class HourInputs:
    hod: int
    forecast: Vec  # point forecast (trips) per zone
    scenarios: Matrix  # (S, Z) forecast-uncertainty scenarios (same for every policy: CRN)
    realized: Vec  # demand realization used to score every policy
    static_target: Vec  # vehicles per zone from historical average shares


Policy = Callable[[Vec, HourInputs], Plan]


def make_policies(arcs: Arcs, c: float, p: Params, zone_cap: Vec, min_service_ratio: float,
                  low_volume: npt.NDArray[np.bool_]) -> dict[str, Policy]:  # fmt: skip
    def ms(h: HourInputs) -> Vec:
        return np.where(low_volume, min_service_ratio * h.forecast, 0.0)

    def proportional(x: Vec, h: HourInputs) -> Plan:
        share = (
            h.forecast / h.forecast.sum() if h.forecast.sum() > 0 else np.full(len(x), 1 / len(x))
        )
        return solve_target(x, p.fleet * share, arcs, c, p)

    return {
        "static_historical": lambda x, h: solve_target(x, h.static_target, arcs, c, p),
        "proportional": proportional,
        "point_forecast_opt": lambda x, h: solve_allocation(x, h.forecast[None], arcs, c, p, zone_cap, ms(h)),
        "uncertainty_aware_opt": lambda x, h: solve_allocation(x, h.scenarios, arcs, c, p, zone_cap, ms(h)),
        "oracle_hindsight": lambda x, h: solve_allocation(x, h.realized[None], arcs, c, p, zone_cap, ms(h)),
    }  # fmt: skip


def simulate_day(policy: Policy, hours: list[HourInputs], start: Vec, net: Network, arcs: Arcs,
                 p: Params, min_service_ratio: float, low_volume: npt.NDArray[np.bool_],
                 record: bool = False) -> dict[str, Any]:  # fmt: skip
    """Fluid simulation of one day. Served trips move their vehicles by the historical OD flow of
    that hour; idle vehicles stay. Total vehicles are conserved exactly every hour."""
    c = net.trips_per_vehicle_hour
    x = start.copy()
    z = len(x)
    served = np.zeros(z)
    demand = np.zeros(z)
    rep_cost = rep_vehicles = rep_minutes = 0.0
    violations = 0
    diags = []
    staged_by_hour: list[Vec] = []
    served_by_hour: list[Vec] = []
    for h in hours:
        plan = policy(x, h)
        q = np.minimum(h.realized, np.maximum(plan.capacity, 0))
        served += q
        demand += h.realized
        rep_cost += float(p.cost_per_minute * np.sum(plan.moves * arcs.minutes))
        rep_vehicles += float(plan.moves.sum())
        rep_minutes += float(np.sum(plan.moves * arcs.minutes))
        need = np.where(low_volume, min_service_ratio * h.forecast, 0.0)
        violations += int(np.sum(plan.capacity < need - 1e-6))
        busy = q / c
        x = (plan.staged - busy) + busy @ net.flow[h.hod]
        if abs(x.sum() - p.fleet) > 1e-6 * max(
            p.fleet, 1
        ):  # explicit: asserts vanish under python -O
            raise RuntimeError(f"vehicle conservation violated: {x.sum():.6f} != {p.fleet}")
        diags.append(plan.diagnostics)
        if record:  # per-hour allocation for the app's maps
            staged_by_hour.append(plan.staged.copy())
            served_by_hour.append(q.copy())
    return {"served": served, "demand": demand, "repositioning_cost": rep_cost,
            "repositioned_vehicles": rep_vehicles, "repositioning_minutes": rep_minutes,
            "min_service_violations": violations, "diagnostics": diags, "end_state": x,
            "hours": len(hours), "staged_by_hour": staged_by_hour, "served_by_hour": served_by_hour}  # fmt: skip
