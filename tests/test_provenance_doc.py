"""docs/provenance.md is generated from result files (Phase 11)."""

from __future__ import annotations

import json
from pathlib import Path

from metropulse import provenance


def test_every_result_appears_with_its_commit_and_nothing_is_invented(tmp_path: Path) -> None:
    reports = tmp_path / "generated"
    (reports / "a").mkdir(parents=True)
    run = {"commit": "abcdef1234567", "dirty": True, "code_dirty": False, "profile": "extended",
           "seed": 7, "config_sha256": "c0ffee00", "uv_lock_sha256": "10ck", "generated_at": "2026-12-12T00:00:00+00:00"}  # fmt: skip
    (reports / "a" / "top.json").write_text(json.dumps({"x": 1, "run": run}))
    (reports / "a" / "nested.json").write_text(
        json.dumps({"summary": {"run": {**run, "code_dirty": None}}})
    )
    (reports / "a" / "plain.json").write_text(json.dumps({"x": 1}))
    md = provenance.write(reports, tmp_path / "p.md").read_text("utf-8")
    assert "2 result files carry run metadata; 1 do not." in md
    assert "| `a/top.json` | `abcdef1` | no | yes | extended | 7 |" in md
    assert "| `a/nested.json` | `abcdef1` | n/a |" in md  # older results: unknown, not "no"
    assert "- `a/plain.json`" in md


def test_the_committed_provenance_page_is_current() -> None:
    root = Path(__file__).parents[1]
    expected = provenance.markdown(provenance.collect(root / "reports" / "generated"))
    assert (root / "docs" / "provenance.md").read_text("utf-8") == expected, (
        "run `metropulse provenance`"
    )
