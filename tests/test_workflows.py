"""Every GitHub Actions step uses an action pinned to a commit SHA, not a moving tag."""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"


def test_every_action_is_pinned_to_a_commit_sha() -> None:
    uses = [(p.name, m.group(1)) for p in sorted(WORKFLOWS.glob("*.yml"))
            for m in re.finditer(r"uses:\s*(\S+)", p.read_text("utf-8"))]  # fmt: skip
    assert uses, "no workflow steps found"
    loose = [(f, u) for f, u in uses if not re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u)]
    assert not loose, loose
