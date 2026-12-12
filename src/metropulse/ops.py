"""Operational plumbing: structured logs, run metadata, atomic writes.

- `log(event, **fields)` writes one JSON object per line to stderr (level via METROPULSE_LOG_LEVEL).
- `run_metadata(settings)` is attached to every generated artifact (code version, git commit,
  config hash, platform) so any number can be traced to the code and config that produced it.
  Pipeline steps take it when they start: generated reports are committed, so a step's own
  outputs would otherwise mark every run `dirty`.
- `atomic_path(path)` builds a file under a temporary name and moves it into place only on
  success, so an interrupted step leaves the previous artifact intact, never a partial one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from metropulse import __version__
from metropulse.config import Settings

_LOGGER = logging.getLogger("metropulse")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "level": record.levelname,
                   "event": record.getMessage(), **getattr(record, "fields", {})}  # fmt: skip
        return json.dumps(payload, default=str)


class _Stderr(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to whatever sys.stderr is now (redirections and test capture included)."""

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, _: Any) -> None:
        pass


def _configure() -> None:
    if _LOGGER.handlers:
        return
    handler = _Stderr()
    handler.setFormatter(_JsonFormatter())
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(os.environ.get("METROPULSE_LOG_LEVEL", "INFO").upper())
    _LOGGER.propagate = False


def log(event: str, level: int = logging.INFO, **fields: Any) -> None:
    _configure()
    _LOGGER.log(level, event, extra={"fields": fields})


CODE_PATHS = ("src", "app", "configs", "pyproject.toml", "uv.lock")


def git_commit(root: Path | None = None) -> dict[str, Any]:
    """Commit of the working tree, or None when there is no repository or no commit yet.
    `dirty`: anything uncommitted, including result files; `code_dirty`: uncommitted changes to
    the code and configuration only, which is what decides whether the commit reproduces a run."""
    where = root or Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=where, capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()  # fmt: skip

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain") != "",
                "code_dirty": git("status", "--porcelain", "--", *CODE_PATHS) != ""}  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "code_dirty": None}


def config_hash(settings: Settings) -> str:
    return hashlib.sha256(settings.model_dump_json().encode()).hexdigest()[:12]


KEY_PACKAGES = (
    "duckdb",
    "pyarrow",
    "pandas",
    "numpy",
    "lightgbm",
    "statsmodels",
    "scipy",
    "ortools",
)
_ROOT = Path(__file__).resolve().parents[2]


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in KEY_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None  # optional extra not installed
    return out


def run_metadata(settings: Settings) -> dict[str, Any]:
    """Everything needed to tie a result to its inputs: code (commit, dirty flag), config (hash
    and seed), dependencies (key versions plus the uv.lock hash that pins all of them) and data
    (hash of the bronze manifest, which lists every source file's SHA-256)."""
    return {"metropulse": __version__, **git_commit(), "config_sha256": config_hash(settings),
            "seed": settings.seed, "profile": settings.profile,
            "uv_lock_sha256": _file_sha256(_ROOT / "uv.lock"), "packages": _versions(),
            "bronze_manifest_sha256": _file_sha256(settings.paths.data_dir / "bronze" / "_manifest.json"),
            "python": platform.python_version(), "platform": platform.platform(),
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary sibling path; on success it replaces `path` (os.replace is atomic on one
    volume). On failure the temporary file is removed and `path` is left as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)  # leftover from a killed run
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def atomic_dir(path: Path) -> Iterator[Path]:
    """Yield an empty temporary sibling directory; on success it replaces `path`. Windows cannot
    rename onto a non-empty directory, so the old one is moved aside first and deleted after; if
    the new one then cannot be moved in, the old one is moved back before the error propagates."""
    tmp, old = (
        path.with_name(f".{path.name}.{os.getpid()}.tmp"),
        path.with_name(f".{path.name}.old"),
    )
    for d in (tmp, old):
        shutil.rmtree(d, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        yield tmp
        had_old = path.exists()
        if had_old:
            path.replace(old)
        try:
            tmp.replace(path)
        except OSError:
            if had_old:
                old.replace(path)
            raise
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def write_json(path: Path, obj: Any) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def active_seconds() -> float:
    """A clock that does not advance while the computer sleeps, for timing model fits.
    Windows: QueryUnbiasedInterruptTime (100 ns units, excludes sleep and hibernation); on Linux
    and macOS time.monotonic does not count suspend. time.perf_counter does count it on Windows,
    and an overnight sleep once recorded a 500-second fit as 46,108 seconds."""
    if sys.platform == "win32":
        import ctypes

        t = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(t)):
            return t.value / 1e7
    return time.monotonic()
