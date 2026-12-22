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
MINUS = chr(0x2212)  # the reports use the typographic minus
DASH = chr(0x2013)  # en dash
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


def test_documents_state_where_the_intervals_fail() -> None:
    zone = pd.read_csv(EXTENDED / "phase4" / "zone_coverage.csv").set_index("zone")
    pooled = (zone["cov_80"] * zone["rows"]).sum() / zone["rows"].sum()
    overall = pd.read_csv(EXTENDED / "phase4" / "overall.csv").set_index("method").loc["regime"]
    outside = (~zone["cov_80"].between(0.75, 0.85)).mean()
    assert abs(pooled - overall["cov_80"]) < 1e-9
    assert abs(outside - overall["zones_outside_75_85"]) < 1e-9
    cov = {z: _pct(c) for z, c in zone["cov_80"].to_dict().items()}
    lga, jfk = cov[138], cov[132]
    note = f"{100 * outside:.0f}% of zones fall outside 75{DASH}85%, and the airports are far below: {lga} at LaGuardia, {jfk} at JFK"  # fmt: skip
    assert note in README
    assert note in (ROOT / "docs" / "executive_report.md").read_text("utf-8")
    card = " ".join(
        (ROOT / "docs" / "model_cards" / "prediction_intervals.md").read_text("utf-8").split()
    )
    assert f"{lga} of 2025 outcomes at LaGuardia, {cov[93]} in Flushing Meadows" in card
    assert f"{cov[34]} in Brooklyn Navy Yard and {jfk} at JFK" in card


def test_dashboard_shows_each_explorer_zones_own_coverage() -> None:
    zone = pd.read_csv(EXTENDED / "phase4" / "zone_coverage.csv").set_index("zone")
    script = (ROOT / "site" / "explorer.js").read_text("utf-8")
    data = json.loads(script.removeprefix("window.EXPLORER=").rstrip(";\n"))
    assert len(data["zones"]) == len(zone) == 263
    for z in data["zones"]:
        assert z["cov"] == round(100 * zone.loc[z["id"], "cov_80_1h"], 1), z["name"]


def test_dashboard_2026_section_matches_the_frozen_run() -> None:
    """The page quotes the corrected p-value for Q4, never the one from the original run."""
    d = EXTENDED / "phase9"
    q = json.loads((d / "phase9_summary.json").read_text("utf-8"))["confirmatory"]
    fixed = json.loads((d / "q4_correction.json").read_text("utf-8"))["corrected"]
    page = (ROOT / "site" / "index.html").read_text("utf-8")
    part = page.split('<section id="holdout">')[1].split("</section>")[0]
    for c in (q["q1_skill_vs_2025"], q["q2_adaptive_vs_frozen"]):
        assert f"{c['ratio']:.3f}{TIMES} ({c['ci_low']:.3f}{DASH}{c['ci_high']:.3f})" in part
    assert _pct(q["q3_coverage_80"]["coverage"]) in part
    assert f">{fixed['holm_adjusted_p']['q4_policy_vs_static']:.3f}<" in part
    acc = pd.read_csv(d / "accuracy_slices.csv", dtype={"slice": str})
    acc = acc[(acc["model"] == "winner_static") & acc["dim"].isin(["all", "month"])]
    assert len(acc) == 22
    for w in acc["wape"]:
        assert _pct(w) in part
    assert "SIMULATED" in part


def test_policy_report_matches_phase3_results() -> None:
    import math

    r = json.loads((EXTENDED / "phase3" / "phase3_results.json").read_text("utf-8"))
    text = (ROOT / "docs" / "policy_report.md").read_text("utf-8")

    def pct(c: float) -> str:
        return f"{100 * (math.exp(c) - 1):.1f}%".replace("-", MINUS)

    p = r["primary"]
    assert f"**{pct(p['coef'])}** | {pct(p['ci_low'])} to {pct(p['ci_high'])}" in text
    c = r["checks"]
    assert (
        f"{pct(c['placebo_date_2024_01_07']['coef'])} ({pct(c['placebo_date_2024_01_07']['ci_low'])}"
        in text
    )
    assert f"p = {c['placebo_geography_downtown_brooklyn']['wild_p']:.3f}" in text
    s = r["synthetic_control"]
    assert (
        f"{s['post_mean_gap_pct']:.1f}%".replace("-", MINUS) in text
        and f"placebo p = {s['p_value']:.2f}" in text
    )
    assert f"The breakdown value is {r['breakdown_m']:.2f}".lower() in text.lower()
    assert r["language"]["label"] in text


def test_the_2026_extension_in_the_docs_matches_its_results() -> None:
    import math

    r, main = (
        json.loads((EXTENDED / d / "phase3_results.json").read_text("utf-8"))
        for d in ("phase3_2026", "phase3")
    )
    docs = [
        (ROOT / "docs" / f).read_text("utf-8")
        for f in ("policy_report.md", "policy/interpretation_2026.md")
    ]

    def pct(c: float) -> str:
        return f"{100 * (math.exp(c) - 1):+.1f}%".replace("-", MINUS)

    gaps = r["persistence"]
    values = [pct(r["primary"]["coef"]), pct(r["its"]["coef"])]
    values += [pct(gaps[k]["coef"]) for k in ("2025", "2026", "change")]
    values += [pct(gaps["change"][k]) for k in ("ci_low", "ci_high")]
    values += [pct(r["checks"]["placebo_geography_downtown_brooklyn"]["coef"])]
    for text in docs:
        assert [v for v in values if v not in text] == []
    # The placebo date uses only pre-announcement data, so both studies must agree (amendment 13).
    name = "placebo_date_2024_01_07"
    assert r["checks"][name]["coef"] == main["checks"][name]["coef"]
    assert r["language"]["failed"] == main["language"]["failed"]


def test_research_report_phase5_table_matches_summary() -> None:
    root = ROOT / "reports" / "generated" / "synthetic" / "extended" / "phase5"
    ladder = json.loads((root / "phase5_summary.json").read_text("utf-8"))["decision"]
    pairs = ladder["paired_cost_vs_lgb_point"]
    assert f"**`{ladder['adopted_policy']}` (adopted)**" in REPORT
    for name, d in pairs.items():
        sign = MINUS if d["diff"] < 0 else "+"
        lo, hi = (f"{MINUS if v < 0 else ''}{abs(v):,.0f}" for v in (d["ci_low"], d["ci_high"]))
        cell = f"{sign}{abs(d['diff']):,.0f} [{lo}, {hi}]"
        if name == "lgb_stochastic_mp":  # stress days only, reported as H7 in prose
            continue
        row = re.search(rf"^\| \**`{name}`.*$", REPORT, re.M)
        assert row and cell in row.group(0), (name, cell)


def test_2026_results_in_the_docs_match_the_phase9_files() -> None:
    p9 = EXTENDED / "phase9"
    s = json.loads((p9 / "phase9_summary.json").read_text("utf-8"))["confirmatory"]
    fix = json.loads((p9 / "q4_correction.json").read_text("utf-8"))
    part3 = REPORT[REPORT.index("# Part III") :]
    for key in ("q1_skill_vs_2025", "q2_adaptive_vs_frozen"):
        assert _ci3(s[key], "ci_low", "ci_high") in part3
    q3 = s["q3_coverage_80"]
    assert f"{_pct(q3['coverage'])} [{_pct(q3['ci_low'])}, {_pct(q3['ci_high'])}]" in part3
    assert f"covered {_pct(q3['coverage'])}" in README
    q4, adj = fix["corrected"]["confirmatory"], fix["corrected"]["holm_adjusted_p"]
    cost = [f"{abs(q4[k]):,.0f}" for k in ("diff", "ci_low", "ci_high")]
    assert f"{MINUS}{cost[0]} [{MINUS}{cost[1]}, {MINUS}{cost[2]}]" in part3
    assert f"| {q4['p']:.4f} | {adj['q4_policy_vs_static']:.4f} |" in part3
    comp = pd.read_csv(EXTENDED / "phase1" / "holdout_comparisons.csv").set_index("model")
    for model in ("winner_cadence", "winner_static"):
        assert _ci3(comp.loc[model].to_dict()) in part3.replace("\n  ", " ")
    acc = pd.read_csv(p9 / "accuracy_slices.csv")
    w = acc[(acc["model"] == "winner_static") & (acc["dim"] == "all")].set_index("year")["wape"]
    assert f"from {_pct(w[2025])} to {_pct(w[2026])}" in README
