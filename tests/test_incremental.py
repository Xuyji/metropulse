"""Incremental warehouse build (ADR-0019 E4): identical outputs, only changed months rebuilt."""

from __future__ import annotations

import os
import shutil
from datetime import timedelta
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from conftest import MONTH, synthetic_trips
from metropulse import warehouse
from metropulse.config import Settings, load_settings

NEXT = "2024-12"


def _shift(table, days: int):  # type: ignore[no-untyped-def]
    """The synthetic November moved by `days`: a second, different month of trips."""
    cols = {}
    for name in table.column_names:
        col = table[name]
        if str(col.type).startswith("timestamp"):
            col = pc.add(col, pc.cast(timedelta(days=days), "duration[us]"))  # type: ignore[arg-type]
        cols[name] = col
    return table.from_pydict(cols, schema=table.schema)


@pytest.fixture
def two_months(synth_settings: Settings, tmp_path: Path) -> Settings:
    src_cfg = synth_settings.paths.data_dir.parent / "configs"
    cfg = tmp_path / "configs"
    shutil.copytree(src_cfg, cfg)
    profile = cfg / "profiles" / "small.yaml"
    text = profile.read_text("utf-8").replace(
        synth_settings.paths.data_dir.parent.as_posix(), tmp_path.as_posix()
    )
    profile.write_text(
        text.replace(f'end_month: "{MONTH}"', f'end_month: "{NEXT}"'), encoding="utf-8"
    )
    bronze = tmp_path / "data" / "bronze"
    shutil.copytree(synth_settings.paths.data_dir / "bronze", bronze)
    pq.write_table(_shift(synthetic_trips(seed=1), 30), bronze / f"fhvhv_tripdata_{NEXT}.parquet")
    return load_settings("small", cfg)


def test_incremental_build_equals_full_build_and_reuses_unchanged_months(
    two_months: Settings,
) -> None:
    s = two_months
    full = warehouse.build(s)
    assert full["mode"] == "full" and len(full["months"]) == 2
    first = warehouse.build(s, incremental=True)
    assert first["parts"] == {"rebuilt": [MONTH, NEXT], "reused": []}
    assert first["fingerprints"] == full["fingerprints"]  # same content, row order aside
    for key in (
        "input_rows",
        "accepted_rows",
        "rejected_rows",
        "output_rows",
        "panel_status_counts",
        "monthly",
    ):
        assert first[key] == full[key], key
    again = warehouse.build(s, incremental=True)
    assert again["parts"] == {"rebuilt": [], "reused": [MONTH, NEXT]}
    assert again["fingerprints"] == full["fingerprints"]


def test_a_changed_month_is_the_only_one_rebuilt(two_months: Settings) -> None:
    s = two_months
    warehouse.build(s, incremental=True)
    f = s.paths.data_dir / "bronze" / f"fhvhv_tripdata_{NEXT}.parquet"
    pq.write_table(_shift(synthetic_trips(seed=2), 30), f)  # TLC republished December
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    inc = warehouse.build(s, incremental=True)
    assert inc["parts"] == {"rebuilt": [NEXT], "reused": [MONTH]}
    assert inc["fingerprints"] == warehouse.build(s)["fingerprints"]  # still equals a full build


def test_build_records_sql_hashes_and_is_reproducible(two_months: Settings) -> None:
    a, b = warehouse.build(two_months), warehouse.build(two_months)
    assert a["fingerprints"] == b["fingerprints"] and a["sql_sha256"] == b["sql_sha256"]
    assert set(a["sql_sha256"]) == {"silver", "data_quality", "zone_hour", "panel", "wait_sample"}
