"""Lineage registry (ADR-0019 E6): consistent, and docs/lineage.md is current."""

from __future__ import annotations

from pathlib import Path

from metropulse import lineage


def test_registry_is_consistent() -> None:
    assert lineage.check() == []
    raw = {n.id for n in lineage.NODES if n.kind == "raw"}
    assert all(n.producer == "external" for n in lineage.NODES if n.id in raw)


def test_lineage_doc_is_current() -> None:
    doc = Path(__file__).parents[1] / "docs" / "lineage.md"
    assert doc.read_text("utf-8") == lineage.markdown(), (
        "docs/lineage.md is stale: run `metropulse lineage`"
    )


def test_unregistered_input_is_reported(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bad = lineage.Node("x", "p", "metropulse.warehouse:build", ("nowhere",))
    monkeypatch.setattr(lineage, "NODES", [*lineage.NODES, bad])
    assert lineage.check() == ["x: input nowhere is not registered"]
