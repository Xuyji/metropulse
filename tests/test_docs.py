"""Phase 10 audit: the README's headline numbers are hand-written, so they are checked against the
committed result files they cite. A rerun that changes a result fails here until the text is
updated."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).parents[1]
TIMES = chr(0xD7)  # multiplication sign, as in the README
README = (ROOT / "README.md").read_text("utf-8")
RESEARCH = ROOT / "reports" / "generated" / "actual" / "study" / "research"
REPORT = (ROOT / "docs" / "research_report.md").read_text("utf-8")
EXTENDED = ROOT / "reports" / "generated" / "actual" / "extended"
MODELS = {"Seasonal naive": "seasonal_naive", "4-week median": "hist_median_4wk", "Poisson GLM": "poisson_glm",
          "Negative binomial GLM": "negbin_glm", "LightGBM default": "lgb_default",
          "LightGBM tuned (Tweedie, 255 leaves)": "lgb_tuned"}  # fmt: skip


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def test_report_wape_table_matches_final_horizon_csv() -> None:
    h = (
        pd.read_csv(RESEARCH / "final_horizon.csv")
        .set_index(["model", "horizon"])["wape"]
        .to_dict()
    )
    for label, model in MODELS.items():
        row = re.search(rf"^\| \**{re.escape(label)}\** \| (.+) \|$", REPORT, re.M)
        assert row, f"report row for {label!r} not found"
        cells = [c.strip("* ") for c in row.group(1).split("|")]
        assert cells == [_pct(h[(model, k)]) for k in (1, 6, 24)], label


def test_readme_headline_matches_the_result_files() -> None:
    comp = pd.read_csv(RESEARCH / "final_comparisons.csv")
    head = comp[(comp["horizon"] == "all") & (comp["model"] == "lgb_tuned") & (comp["reference"] == "seasonal_naive")].iloc[0]  # fmt: skip
    wape = pd.read_csv(RESEARCH / "final_horizon.csv").set_index(["model", "horizon"])["wape"]
    assert f"has {_pct(wape[('lgb_tuned', 1)])} error at 1 hour" in README
    assert f"**{head['ratio']:.2f}{TIMES} the error of a" in README
    assert f"(95% interval {head['ci_low']:.2f}-{head['ci_high']:.2f})" in README
    wh = json.loads(
        (ROOT / "reports" / "generated" / "actual" / "study" / "warehouse_run.json").read_text(
            "utf-8"
        )
    )
    assert f"{wh['input_rows']:,} NYC TLC public records" in README
    assert f"{wh['accepted_rows']:,} accepted" in README and f"{wh['rejected_rows']:,}" in README
    rep = json.loads(
        next(
            (ROOT / "reports" / "generated" / "reproduction").glob("*/reproduction.json")
        ).read_text("utf-8")
    )
    if "every compared result table matched exactly" in README:
        assert rep["tables_identical"] == rep["tables_compared"]
        assert all(float(t["max_rel_diff"]) == 0 for t in rep["tables"] if "max_rel_diff" in t)


def _ci3(r: dict[Any, Any], lo: str = "fw_ci_low", hi: str = "fw_ci_high") -> str:
    return f"{r['ratio']:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]"


def test_phase_results_in_the_reports_match_their_files() -> None:
    sel = pd.read_csv(EXTENDED / "phase1" / "select_comparisons.csv")
    flow = sel[(sel["slice"] == "all zones") & (sel["candidate"] == "lgb_flow")].iloc[0].to_dict()
    assert f"**{_ci3(flow)}**" in REPORT
    passed = sel[(sel["slice"] == "all zones") & (sel["fw_ci_high"] < 1)]
    assert (
        f"{len(passed)} of {len(sel[sel['slice'] == 'all zones'])} alternatives beat the incumbent"
        in README
    )
    p4 = pd.read_csv(EXTENDED / "phase4" / "overall.csv").set_index("method")
    reg = p4.loc["regime"].to_dict()
    reg["ratio"] = reg["wis_ratio"]
    assert f"**{_ci3(reg)}**" in REPORT and f"**{_pct(reg['cov_80'])}**" in REPORT
    assert f"80% intervals covered {_pct(reg['cov_80'])} in 2025" in README
