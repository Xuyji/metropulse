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


def test_benchmarks_doc_e10_table_matches_results() -> None:
    import json
    import re
    import statistics

    run = sorted((ROOT / "reports" / "generated" / "benchmarks").glob("phase7_*"))[-1]
    results = json.loads((run / "results.json").read_text("utf-8"))
    doc = (ROOT / "docs" / "benchmarks.md").read_text("utf-8")
    assert f"`reports/generated/benchmarks/{run.name}/`" in doc
    for months in (1, 3, 7, 12, 24, 36):
        secs = [e["result"]["seconds"] for e in results if e["experiment"] == "E10" and e["label"] == f"{months} months, full"]  # fmt: skip
        row = re.search(rf"^\| {months} \| [^|]+ \| {len(secs)} \| ([\d.]+) \|", doc, re.M)
        assert row and float(row.group(1)) == round(statistics.median(secs), 1), months
