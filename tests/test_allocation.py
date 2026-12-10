"""Phase 5 LP tests (synthetic network; outputs are SIMULATED by design)."""

from __future__ import annotations

import numpy as np
import pytest

from metropulse.allocation import Planner, Risk, sparse_flows
from metropulse.fleet import Arcs, solve_allocation
from test_fleet import Z, _params, tiny_network


def _planner(minutes: float = 10.0, cost: float = 0.5, cap: float = 1e9) -> Planner:
    net = tiny_network(minutes)
    return Planner(Arcs.build(net, 20), net.trips_per_vehicle_hour, _params(cost=cost),
                   np.full(Z, cap), sparse_flows(net.flow))  # fmt: skip


def test_single_period_single_scenario_matches_the_adr_0009_lp() -> None:
    net = tiny_network()
    arcs = Arcs.build(net, 20)
    c = net.trips_per_vehicle_hour
    rng = np.random.default_rng(0)
    for _ in range(5):
        state = np.zeros(Z)
        state[:3] = rng.uniform(0, 8, 3)
        demand = np.zeros(Z)
        demand[:3] = rng.uniform(0, 30, 3)
        cap = np.full(Z, 1e9)
        cap[:3] = rng.uniform(3, 10, 3)
        ms = np.zeros(Z)
        ms[2] = rng.uniform(0, 10)
        glop = solve_allocation(state, demand[None], arcs, c, _params(), cap, ms)
        planner = Planner(arcs, c, _params(), cap, sparse_flows(net.flow))
        highs = planner.solve(state, demand[None, None], ms[None], [8])
        assert highs.diagnostics["status"] == "optimal"
        assert highs.diagnostics["objective"] == pytest.approx(
            glop.diagnostics["objective"], rel=1e-6, abs=1e-6
        )
        assert highs.capacity.sum() == pytest.approx(glop.capacity.sum(), rel=1e-6, abs=1e-6)


def test_lookahead_prepositions_for_next_hour_demand() -> None:
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros((1, 2, Z))
    demand[0, 1, 1] = 20  # demand appears only in the second hour, in zone 2
    p = _planner()
    myopic = p.solve(state, demand[:, :1], np.zeros((1, Z)), [8])
    ahead = p.solve(state, demand, np.zeros((2, Z)), [8, 9])
    assert myopic.moves.sum() == pytest.approx(0.0, abs=1e-9)
    assert ahead.staged[1] > 5  # moved now: arriving next hour would lose 10 of 60 minutes


def test_lookahead_accounts_for_vehicles_carried_by_trips() -> None:
    """Zone 1 trips all go to zone 2 (tiny network: uniform over zones 1-3), so serving hour-0
    demand delivers vehicles; conservation through the flow must keep the fleet constant."""
    p = _planner(cost=0.0)
    state = np.zeros(Z)
    state[0] = 6
    demand = np.zeros((1, 3, Z))
    demand[0, :, 0] = 5
    demand[0, 2, 1] = 5
    plan = p.solve(state, demand, np.zeros((3, Z)), [8, 9, 10])
    assert plan.diagnostics["status"] == "optimal"
    assert plan.staged.sum() == pytest.approx(6.0)


@pytest.mark.parametrize("risk", [Risk("minimax"), Risk("cvar", alpha=0.5, lam=10.0)])
def test_risk_averse_plans_hedge_between_scenarios(risk: Risk) -> None:
    p = _planner(cost=0.01)
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros((2, 1, Z))
    demand[0, 0, 1] = 40  # scenario A: all demand in zone 2
    demand[1, 0, 2] = 40  # scenario B: all demand in zone 3
    plan = p.solve(state, demand, np.zeros((1, Z)), [8], risk)
    assert plan.diagnostics["status"] == "optimal"
    assert plan.staged[1] == pytest.approx(
        plan.staged[2], abs=1e-6
    )  # even split: worst cases equal
    assert plan.staged[1] > 4


def test_risk_spec_is_validated() -> None:
    with pytest.raises(ValueError):
        Risk("var")
    with pytest.raises(ValueError):
        Risk("cvar", alpha=1.0)


def test_sparse_flows_keep_most_mass_and_renormalise() -> None:
    rng = np.random.default_rng(1)
    flow = rng.dirichlet(np.full(20, 0.3), size=(2, 20))
    sparse = sparse_flows(flow, mass=0.9)
    for full, sm in zip(flow, sparse, strict=True):
        dense = sm.toarray()
        np.testing.assert_allclose(dense.sum(axis=1), 1.0)
        kept = np.where(dense > 0, full, 0).sum(axis=1)
        assert (kept >= 0.9 - 1e-12).all()
        assert (dense > 0).sum() < full.size


def test_switching_off_later_repositioning_removes_that_recourse() -> None:
    """Hour 0 needs every vehicle in zone 1; hour 1's demand is in zone 2. With recourse the
    plan expects to move vehicles in hour 1; without it, it cannot, so its cost is higher."""
    p = _planner(cost=0.01)
    state = np.zeros(Z)
    state[0] = 10
    demand = np.zeros((1, 2, Z))
    demand[0, 0, 0] = 25  # = capacity of 10 vehicles in zone 1
    demand[0, 1, 1] = 25
    ms = np.zeros((2, Z))
    on = p.solve(state, demand, ms, [8, 9])
    off = p.solve(state, demand, ms, [8, 9], recourse_moves=False)
    assert on.diagnostics["status"] == off.diagnostics["status"] == "optimal"
    assert off.diagnostics["objective"] > on.diagnostics["objective"] + 1.0
