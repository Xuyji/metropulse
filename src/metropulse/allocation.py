"""Phase 5 (ADR-0017): multi-period, scenario-based and risk-sensitive allocation LPs.

SIMULATED. One LP builder in sparse matrix form, solved with HiGHS. With one scenario and one
period it is the ADR-0009 LP (`fleet.solve_allocation`); with more periods it plans a rolling
horizon with vehicle conservation through the OD flows; with scenarios it is a two-stage sample
average approximation (first-hour moves shared), optionally with a CVaR or worst-case term.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.optimize import linprog

from metropulse.fleet import Arcs, Params, Plan, _apply, _feasible

Vec = npt.NDArray[np.float64]
HIGHS_STATUS = {0: "optimal", 1: "iteration_limit", 2: "infeasible", 3: "unbounded", 4: "numerical"}


@dataclass(frozen=True)
class Risk:
    kind: str = "mean"  # mean | cvar | minimax
    alpha: float = 0.9
    lam: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in ("mean", "cvar", "minimax") or not 0 < self.alpha < 1 or self.lam < 0:
            raise ValueError(f"bad risk spec {self}")


def sparse_flows(flow: npt.NDArray[np.float64], mass: float = 0.95) -> list[sp.csr_matrix]:
    """Per hour of day, each origin's largest destinations covering `mass` of its flow,
    renormalised (planning model only; the simulator uses the full flow)."""
    out = []
    for p in flow:
        order = np.argsort(-p, axis=1)
        ps = np.take_along_axis(p, order, axis=1)
        keep_sorted = (np.cumsum(ps, axis=1) - ps) < mass  # keep until the mass is reached
        keep = np.zeros_like(keep_sorted)
        np.put_along_axis(keep, order, keep_sorted, axis=1)
        q = np.where(keep, p, 0.0)
        q /= q.sum(axis=1, keepdims=True)
        out.append(sp.csr_matrix(q))
    return out


class Planner:
    """Builds and solves the ADR-0017 LP. Variables (in this order): r0, k0, e0 (shared first
    hour); q_s0 per scenario; per scenario and later hour: r, x, k, q, e; then risk variables."""

    def __init__(self, arcs: Arcs, c: float, p: Params, zone_cap: Vec,
                 flows: list[sp.csr_matrix]) -> None:  # fmt: skip
        self.arcs, self.c, self.p, self.zone_cap, self.flows = arcs, c, p, zone_cap, flows
        z, a = len(zone_cap), len(arcs.src)
        cols = np.arange(a)
        self.Out = sp.csr_matrix((np.ones(a), (arcs.src, cols)), shape=(z, a))
        self.In = sp.csr_matrix((np.ones(a), (arcs.dst, cols)), shape=(z, a))
        self.InEff = sp.csr_matrix((1 - arcs.minutes / 60, (arcs.dst, cols)), shape=(z, a))
        self.move_cost = p.cost_per_minute * arcs.minutes
        self.eye = sp.identity(z, format="csr")

    def solve(self, state: Vec, demand: npt.NDArray[np.float64], min_service: npt.NDArray[np.float64],
              hods: list[int], risk: Risk = Risk(), recourse_moves: bool = True) -> Plan:  # fmt: skip
        """demand: (S, H, Z) scenario paths (equal weight); min_service: (H, Z); hods: hour of
        day of each period (selects the OD flow for conservation). recourse_moves=False fixes
        later-hour repositioning at zero (vehicles still serve and flow): a much smaller LP."""
        t0 = time.perf_counter()
        n_s, n_h, z = demand.shape
        a = len(self.arcs.src)
        c, u, v = self.c, self.p.unmet_penalty, self.p.min_service_penalty
        pi = 1.0 / n_s
        wm = 1e-3 if risk.kind == "minimax" else 1.0  # minimax: mean term only breaks ties

        # ---- variable layout
        off: dict[tuple[str, int, int], int] = {}
        n = 0

        def block(name: str, s: int, h: int, size: int) -> None:
            nonlocal n
            off[(name, s, h)] = n
            n += size

        block("r", -1, 0, a)
        block("k", -1, 0, z)
        block("e", -1, 0, z)
        for s in range(n_s):
            block("q", s, 0, z)
            for h in range(1, n_h):
                for name, size in (("r", a), ("x", z), ("k", z), ("q", z), ("e", z)):
                    block(name, s, h, size)
        if risk.kind == "cvar":
            block("eta", -1, 0, 1)
            block("zs", -1, 0, n_s)
        elif risk.kind == "minimax":
            block("t", -1, 0, 1)

        def col(name: str, s: int, h: int) -> int:
            return off[(name, -1 if h == 0 and name in ("r", "k", "e") else s, h)]

        cost = np.zeros(n)
        lb, ub = np.zeros(n), np.full(n, np.inf)
        ub_rows: list[sp.coo_matrix] = []
        ub_rhs: list[Vec] = []
        eq_rows: list[sp.coo_matrix] = []
        eq_rhs: list[Vec] = []

        def rows(terms: list[tuple[int, sp.spmatrix]], m: int) -> sp.coo_matrix:
            parts = []
            for start, mat in terms:
                cm = sp.coo_matrix(mat)
                parts.append((cm.row, cm.col + start, cm.data))
            r = np.concatenate([p_[0] for p_ in parts])
            cc = np.concatenate([p_[1] for p_ in parts])
            d = np.concatenate([p_[2] for p_ in parts])
            return sp.coo_matrix((d, (r, cc)), shape=(m, n))

        eye = self.eye
        # ---- first hour (shared)
        r0, k0, e0 = col("r", 0, 0), col("k", 0, 0), col("e", 0, 0)
        ub_rows.append(rows([(r0, self.Out)], z))
        ub_rhs.append(state)
        eq_rows.append(rows([(k0, eye), (r0, c * (self.Out - self.InEff))], z))
        eq_rhs.append(c * state)
        ub_rows.append(rows([(r0, self.In - self.Out)], z))
        ub_rhs.append(np.maximum(self.zone_cap, state) - state)
        ms0 = np.flatnonzero(min_service[0] > 0)
        if len(ms0):
            sel = eye[ms0]
            ub_rows.append(rows([(k0, -sel), (e0, -sel)], len(ms0)))
            ub_rhs.append(-min_service[0, ms0])
        cost[r0 : r0 + a] = wm * self.move_cost
        cost[e0 : e0 + z] = v
        for s in range(n_s):
            q0 = col("q", s, 0)
            ub_rows.append(rows([(q0, eye), (k0, -eye)], z))
            ub_rhs.append(np.zeros(z))
            for h in range(1, n_h):
                r, x, k = col("r", s, h), col("x", s, h), col("k", s, h)
                q, e = col("q", s, h), col("e", s, h)
                ub_rows.append(rows([(r, self.Out), (x, -eye)], z))
                ub_rhs.append(np.zeros(z))
                eq_rows.append(rows([(k, eye), (x, -c * eye), (r, c * (self.Out - self.InEff))], z))
                eq_rhs.append(np.zeros(z))
                ub_rows.append(rows([(r, self.In)], z))
                ub_rhs.append(self.zone_cap.astype(float))
                ub_rows.append(rows([(q, eye), (k, -eye)], z))
                ub_rhs.append(np.zeros(z))
                msh = np.flatnonzero(min_service[h] > 0)
                if len(msh):
                    sel = eye[msh]
                    ub_rows.append(rows([(k, -sel), (e, -sel)], len(msh)))
                    ub_rhs.append(-min_service[h, msh])
                cost[r : r + a] = wm * pi * self.move_cost
                if not recourse_moves:
                    ub[r : r + a] = 0.0  # removed by presolve
                cost[e : e + z] = pi * v
            # vehicle conservation: x_{h+1} = x_h - out + in - (I - P^T) q / c
            for h in range(n_h - 1):
                leave = (eye - self.flows[hods[h]].T.tocsr()) / c
                nxt, q, r = col("x", s, h + 1), col("q", s, h), col("r", s, h)
                terms = [(nxt, eye), (r, self.Out - self.In), (q, leave)]
                if h == 0:
                    eq_rhs.append(state.astype(float))
                else:
                    terms.append((col("x", s, h), -eye))
                    eq_rhs.append(np.zeros(z))
                eq_rows.append(rows(terms, z))
            for h in range(n_h):
                q = col("q", s, h)
                ub[q : q + z] = demand[s, h]
                cost[q : q + z] = -wm * pi * u
        # ---- risk: L_s = u sum_h (D_sh - q_sh) + moves cost (first hour + scenario s)
        if risk.kind != "mean":
            const = u * demand.sum(axis=(1, 2))
            for s in range(n_s):
                terms = [(col("q", s, h), sp.csr_matrix(np.full((1, z), -u))) for h in range(n_h)]
                terms.append((r0, sp.csr_matrix(self.move_cost[None])))
                terms += [(col("r", s, h), sp.csr_matrix(self.move_cost[None]))
                          for h in range(1, n_h)]  # fmt: skip
                if risk.kind == "cvar":
                    terms += [(off[("eta", -1, 0)], sp.csr_matrix([[-1.0]])),
                              (off[("zs", -1, 0)] + s, sp.csr_matrix([[-1.0]]))]  # fmt: skip
                else:
                    terms.append((off[("t", -1, 0)], sp.csr_matrix([[-1.0]])))
                ub_rows.append(rows(terms, 1))
                ub_rhs.append(np.array([-const[s]]))
            if risk.kind == "cvar":
                eta = off[("eta", -1, 0)]
                lb[eta] = -np.inf
                cost[eta] = risk.lam
                zs = off[("zs", -1, 0)]
                cost[zs : zs + n_s] = risk.lam * pi / (1 - risk.alpha)
            else:
                t = off[("t", -1, 0)]
                lb[t] = -np.inf
                cost[t] = 1.0

        a_ub, a_eq = sp.vstack(ub_rows).tocsr(), sp.vstack(eq_rows).tocsr()
        built = time.perf_counter()
        res = linprog(cost, A_ub=a_ub, b_ub=np.concatenate(ub_rhs), A_eq=a_eq,
                      b_eq=np.concatenate(eq_rhs), bounds=np.column_stack([lb, ub]), method="highs")  # fmt: skip
        ok = res.status == 0
        moves = np.clip(res.x[r0 : r0 + a], 0, None) if ok else np.zeros(a)
        staged, cap = _apply(state, self.arcs, _feasible(state, self.arcs, moves), c)
        objective = float(res.fun) + (
            wm * u * float(demand.sum()) * pi if ok and risk.kind == "mean" else 0.0
        )
        return Plan(moves, cap, staged, {
            "status": HIGHS_STATUS.get(res.status, str(res.status)), "solver": "highs",
            "variables": n, "constraints": a_ub.shape[0] + a_eq.shape[0],
            "nonzeros": a_ub.nnz + a_eq.nnz, "objective": objective if ok else float("nan"),
            "build_seconds": built - t0, "solve_seconds": time.perf_counter() - built,
            "min_service_slack": float(res.x[e0 : e0 + z].sum()) if ok else float("nan"),
        })  # fmt: skip
