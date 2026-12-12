"""Run provenance (Phase 10 audit): untracked result files must not make a run look like it came
from uncommitted code, and uncommitted code must be visible."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from metropulse.ops import git_commit


def test_code_dirty_ignores_result_files_but_not_code(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    assert git_commit(tmp_path) == {
        "commit": git_commit(tmp_path)["commit"],
        "dirty": False,
        "code_dirty": False,
    }
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "result.json").write_text("{}", encoding="utf-8")
    state = git_commit(tmp_path)
    assert state["dirty"] is True and state["code_dirty"] is False  # a new result file only
    (tmp_path / "src" / "m.py").write_text("x = 2\n", encoding="utf-8")
    assert git_commit(tmp_path)["code_dirty"] is True
