"""Catalog of the public TLC files a profile needs. Downloading is Phase 1 (docs/roadmap.md)."""

from __future__ import annotations

from metropulse.config import Settings


def month_range(start: str, end: str) -> list[str]:
    """Inclusive list of "YYYY-MM" months from start to end."""
    year, month = int(start[:4]), int(start[5:7])
    out: list[str] = []
    while (current := f"{year:04d}-{month:02d}") <= end:
        out.append(current)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def trip_file_url(base_url: str, dataset: str, month: str) -> str:
    return f"{base_url.rstrip('/')}/{dataset}_tripdata_{month}.parquet"


def planned_urls(settings: Settings) -> list[str]:
    d = settings.data
    trips = [
        trip_file_url(d.base_url, d.dataset, m) for m in month_range(d.start_month, d.end_month)
    ]
    return [*trips, d.zone_lookup_url]
