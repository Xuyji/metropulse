"""Model registry: promotion, rollback, audit trail (ADR-0018)."""

from __future__ import annotations

from pathlib import Path

import pytest

from metropulse.registry import Registry, RegistryError


def test_promote_and_rollback_keep_an_auditable_trail(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    reg = Registry(path)
    reg.register("a", {"recipe": "lgb"})
    reg.promote("a", {"reason": "initial"})
    reg.register("b", {"recipe": "cat"})
    reg.promote("b", {"ratio": 0.95})
    assert reg.champion() == "b" and reg.versions["a"]["state"] == "shadow"
    assert reg.rollback({"alarm": "2025-03-01"}) == "a"
    assert reg.champion() == "a" and reg.versions["b"]["state"] == "shadow"
    again = Registry(path)  # persisted
    assert again.champion() == "a"
    assert [e["kind"] for e in again.events] == [
        "register",
        "promote",
        "register",
        "promote",
        "rollback",
    ]
    assert again.events[-1]["evidence"] == {"alarm": "2025-03-01", "previous_champion": "b"}
    assert again.rollback({"reason": "undo"}) == "b"  # a rollback can itself be undone


def test_registry_refuses_unsafe_changes(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "r.json")
    with pytest.raises(RegistryError):
        reg.rollback({})  # no champion
    reg.register("a", {})
    with pytest.raises(RegistryError):
        reg.register("a", {})  # versions are immutable
    reg.promote("a", {})
    with pytest.raises(RegistryError):
        reg.rollback({})  # first champion: nothing to restore
    with pytest.raises(RegistryError):
        reg.retire("a")  # cannot retire the champion
    with pytest.raises(RegistryError):
        reg.promote("zzz", {})
    reg.register("b", {})
    reg.retire("b")
    with pytest.raises(RegistryError):
        reg.promote("b", {})
