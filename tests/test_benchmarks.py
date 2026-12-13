"""The Phase 7 benchmark harness: its plan must name only real cases (a shadowed variable once
made `plan` return an int, so the harness crashed before measuring anything)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_phase7_plan_lists_known_cases() -> None:
    spec = importlib.util.spec_from_file_location("phase7", ROOT / "benchmarks" / "phase7.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exps = ["E1", "E2", "E3", "E4", "E8", "E9", "E10", "E11"]
    jobs = mod.plan(exps)
    assert isinstance(jobs, list) and jobs
    assert {j[0] for j in jobs} == set(exps)
    assert all(case in mod.CASES for _, case, _, _ in jobs)
    assert [j[3]["jobs"] for j in jobs if j[1] == "phase5_jobs"] == [1, 2, 4]
