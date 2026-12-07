"""Synthetic bronze data shaped like real HVFHV files (schema checked against 2024-11 footers).

Used only by tests. It is labeled synthetic and never written under reports/.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from metropulse.config import Settings, load_settings

MONTH = "2024-11"  # contains the DST fall-back hour (2024-11-03 01:00)
MISSING_HOUR = datetime(2024, 11, 20, 4)  # no trips at all citywide -> missing, not zero
ACTIVE_ZONES = [1, 2, 3, 4, 5]
# A real-looking trip whose pickup precedes its request (1.2% of real trips): counted as a trip,
# excluded from wait-time statistics.
BAD_WAIT_HOUR = datetime(2024, 11, 8, 14)


def synthetic_trips(seed: int = 0) -> pa.Table:
    rng = np.random.default_rng(seed)
    rows: dict[str, list[object]] = {k: [] for k in (
        "hvfhs_license_num", "request_datetime", "on_scene_datetime", "pickup_datetime",
        "dropoff_datetime", "PULocationID", "DOLocationID", "trip_miles", "trip_time",
        "base_passenger_fare")}  # fmt: skip
    h = datetime(2024, 11, 1)
    while h < datetime(2024, 12, 1):
        if h != MISSING_HOUR:
            for z in ACTIVE_ZONES:
                lam = z * (3 + 2 * np.sin(2 * np.pi * h.hour / 24))
                for _ in range(rng.poisson(lam)):
                    pu = h + timedelta(seconds=int(rng.integers(0, 3600)))
                    wait = int(rng.integers(60, 900))
                    dur = int(rng.integers(300, 1800))
                    vals = ["HV0003" if rng.random() < 0.7 else "HV0005", pu - timedelta(seconds=wait),
                            None, pu, pu + timedelta(seconds=dur), z, int(rng.integers(1, 264)),
                            float(rng.uniform(0.5, 10)), dur, float(rng.uniform(8, 60))]  # fmt: skip
                    for k, v in zip(rows, vals, strict=True):
                        rows[k].append(v)
        h += timedelta(hours=1)
    bad = [  # one row per reject reason
        ["HV0003", datetime(2024, 11, 5, 9), None, datetime(2024, 11, 5, 9, 5), datetime(2024, 11, 5, 9, 20), 264, 1, 1.0, 900, 10.0],
        ["HV0003", datetime(2024, 10, 31, 23), None, datetime(2024, 10, 31, 23, 50), datetime(2024, 11, 1, 0, 5), 1, 1, 1.0, 900, 10.0],
        ["HV0003", datetime(2024, 11, 6, 9), None, datetime(2024, 11, 6, 9, 5), datetime(2024, 11, 6, 9, 0), 1, 1, 1.0, 300, 10.0],
    ]  # fmt: skip
    dup = ["HV0005", datetime(2024, 11, 7, 10), None, datetime(2024, 11, 7, 10, 5),
           datetime(2024, 11, 7, 10, 25), 2, 3, 2.0, 1200, 20.0]  # fmt: skip
    neg_wait = ["HV0003", BAD_WAIT_HOUR + timedelta(minutes=20), None,
                BAD_WAIT_HOUR + timedelta(minutes=10), BAD_WAIT_HOUR + timedelta(minutes=30),
                3, 4, 2.0, 1200, 15.0]  # fmt: skip
    for r in [*bad, dup, dup, neg_wait]:  # the identical pair must both count
        for k, cell in zip(rows, r, strict=True):
            rows[k].append(cell)
    schema = pa.schema([
        ("hvfhs_license_num", pa.string()), ("request_datetime", pa.timestamp("us")),
        ("on_scene_datetime", pa.timestamp("us")), ("pickup_datetime", pa.timestamp("us")),
        ("dropoff_datetime", pa.timestamp("us")), ("PULocationID", pa.int32()),
        ("DOLocationID", pa.int32()), ("trip_miles", pa.float64()), ("trip_time", pa.int64()),
        ("base_passenger_fare", pa.float64()),
    ])  # fmt: skip
    return pa.table(rows, schema=schema)


@pytest.fixture(scope="session")
def synth_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("synth")
    cfg = root / "configs"
    (cfg / "profiles").mkdir(parents=True)
    base = (Path(__file__).parents[1] / "configs" / "base.yaml").read_text(encoding="utf-8")
    (cfg / "base.yaml").write_text(base, encoding="utf-8")
    (cfg / "profiles" / "small.yaml").write_text(
        f"""
data: {{start_month: "{MONTH}", end_month: "{MONTH}", sample_fraction: 1.0}}
compute: {{threads: 2, memory_limit: 2GB}}
paths: {{data_dir: "{(root / "data").as_posix()}", reports_dir: "{(root / "reports").as_posix()}"}}
model: {{train_end: 2024-11-15, calib_end: 2024-11-22, wait_sample_fraction: 1.0, boosting_rounds: 20}}
stress_periods: [{{name: thanksgiving, start: 2024-11-27, end: 2024-11-30}}]
""",
        encoding="utf-8",
    )
    settings = load_settings("small", cfg)
    bronze = settings.paths.data_dir / "bronze"
    bronze.mkdir(parents=True)
    pq.write_table(synthetic_trips(), bronze / f"fhvhv_tripdata_{MONTH}.parquet")
    lines = ["LocationID,Borough,Zone,service_zone"]
    lines += [f"{i},{'Manhattan' if i % 2 else 'Queens'},Zone {i},Boro Zone" for i in range(1, 266)]
    (bronze / "taxi_zone_lookup.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (bronze / "_manifest.json").write_text('{"files": {}}', encoding="utf-8")
    return settings


@pytest.fixture(scope="session")
def app_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Complete tiny artifact set for the API and app (tests/app_fixtures.py)."""
    from app_fixtures import build

    return build(tmp_path_factory.mktemp("app"))


@pytest.fixture
def api_store(app_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> object:
    """Point the API at the fixture artifacts instead of the real study data."""
    from metropulse.api import main
    from metropulse.api.service import Store

    store = Store(app_settings, reliability_profile="pilot")
    monkeypatch.setattr(main, "store", lambda: store)
    main._scenario_cached.cache_clear()
    return store
