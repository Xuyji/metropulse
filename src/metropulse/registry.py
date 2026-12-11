"""Model registry with promotion and rollback (ADR-0018). Append-only: versions are never
edited or deleted, and every state change is an event carrying its evidence, so a rollback can
be audited and itself rolled back."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATES = ("shadow", "champion", "retired")


class RegistryError(RuntimeError):
    pass


class Registry:
    def __init__(self, path: Path) -> None:
        self.path = path
        if path.exists():
            data = json.loads(path.read_text("utf-8"))
            self.versions: dict[str, dict[str, Any]] = data["versions"]
            self.events: list[dict[str, Any]] = data["events"]
        else:
            self.versions, self.events = {}, []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"versions": self.versions, "events": self.events}, indent=1, default=str),
                       encoding="utf-8")  # fmt: skip
        tmp.replace(self.path)  # atomic: a crash never leaves a half-written registry

    def _event(self, kind: str, version: str, at: str | None, evidence: dict[str, Any]) -> None:
        self.events.append({"seq": len(self.events) + 1, "kind": kind, "version": version,
                            "at": at or datetime.now(UTC).isoformat(timespec="seconds"),
                            "evidence": evidence})  # fmt: skip

    def register(self, version: str, info: dict[str, Any], at: str | None = None) -> None:
        if version in self.versions:
            raise RegistryError(f"version {version!r} already registered (versions are immutable)")
        self.versions[version] = {**info, "state": "shadow"}
        self._event("register", version, at, {})
        self._save()

    def champion(self) -> str | None:
        found = [v for v, i in self.versions.items() if i["state"] == "champion"]
        if len(found) > 1:
            raise RegistryError(f"more than one champion: {found}")
        return found[0] if found else None

    def promote(self, version: str, evidence: dict[str, Any], at: str | None = None) -> None:
        """Make `version` champion; the previous champion returns to shadow so it can be
        compared and restored."""
        if version not in self.versions:
            raise RegistryError(f"unknown version {version!r}")
        if self.versions[version]["state"] == "retired":
            raise RegistryError(f"{version!r} is retired")
        old = self.champion()
        if old == version:
            return
        if old is not None:
            self.versions[old]["state"] = "shadow"
        self.versions[version]["state"] = "champion"
        self._event("promote", version, at, {**evidence, "previous_champion": old})
        self._save()

    def rollback(self, evidence: dict[str, Any], at: str | None = None) -> str:
        """Restore the champion before the most recent promotion that is still in force."""
        current = self.champion()
        if current is None:
            raise RegistryError("no champion to roll back from")
        for e in reversed(self.events):
            if e["kind"] in ("promote", "rollback") and e["version"] == current:
                previous = e["evidence"].get("previous_champion")
                break
        else:
            raise RegistryError("no promotion to roll back")
        if previous is None:
            raise RegistryError("the current champion was the first; nothing to roll back to")
        self.versions[current]["state"] = "shadow"
        self.versions[previous]["state"] = "champion"
        self._event("rollback", previous, at, {**evidence, "previous_champion": current})
        self._save()
        return str(previous)

    def retire(self, version: str, at: str | None = None) -> None:
        if self.versions[version]["state"] == "champion":
            raise RegistryError("promote another version before retiring the champion")
        self.versions[version]["state"] = "retired"
        self._event("retire", version, at, {})
        self._save()
