"""Bronze layer: download TLC files with retries, verify them, and record a source manifest.

TLC publishes no checksums, so integrity is: byte count == Content-Length, the Parquet footer
parses, and the schema meets the contract below. The SHA-256 recorded on first download is
re-checked every time a cached file is reused, so silent local corruption is caught.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from metropulse.config import Settings
from metropulse.contracts import check_trip_file, check_zone_lookup
from metropulse.ops import log, write_json
from metropulse.sources import planned_urls

Opener = Callable[..., Any]


def bronze_dir(settings: Settings) -> Path:
    return settings.paths.data_dir / "bronze"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(
    url: str, dest: Path, *, retries: int = 4, opener: Opener = urllib.request.urlopen
) -> None:
    """Stream url to dest atomically; retry with exponential backoff; reject short reads."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with opener(url, timeout=60) as resp, tmp.open("wb") as out:
                expected = int(resp.headers.get("Content-Length", -1))
                got = 0
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    got += len(chunk)
            if expected >= 0 and got != expected:
                raise OSError(f"short read: {got} of {expected} bytes")
            tmp.replace(dest)
            return
        except OSError:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2**attempt)


def ingest(settings: Settings, *, opener: Opener = urllib.request.urlopen) -> dict[str, Any]:
    """Download every planned file not already cached and verified; write the manifest."""
    out_dir = bronze_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "_manifest.json"
    old: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    files: dict[str, Any] = {}
    for url in planned_urls(settings):
        name = url.rsplit("/", 1)[1]
        dest = out_dir / name
        prev = old.get("files", {}).get(name)
        cached = dest.exists() and prev is not None and prev["sha256"] == sha256(dest)
        entry: dict[str, Any] = dict(prev) if cached and prev else {}
        if not cached:
            started = time.perf_counter()
            download(url, dest, opener=opener)
            entry = {
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256(dest),
                "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "download_seconds": round(time.perf_counter() - started, 1),
            }
        entry |= check_trip_file(dest) if name.endswith(".parquet") else check_zone_lookup(dest)
        files[name] = entry
        manifest = {"dataset": settings.data.dataset, "files": {**old.get("files", {}), **files}}
        write_json(manifest_path, manifest)  # per file, atomically: a crash keeps finished files
        log("ingest.file", file=name, rows=entry.get("rows"), cached=cached)
    return {"dataset": settings.data.dataset, "files": files}
