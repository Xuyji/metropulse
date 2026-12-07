"""Layout guard for the API's forecast file: the two read patterns must stay prunable.

Timing is too noisy for CI, so this checks the structure that made `/forecasts` ~3.5x faster
(docs/benchmarks.md, performance ledger): how many row groups each request has to decode.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from metropulse.serving import FORECAST_ROW_GROUP, write_forecasts


def _frame() -> pd.DataFrame:
    hours = pd.date_range("2025-01-01", "2025-02-28 23:00", freq="h")
    rng = np.random.default_rng(0)
    rows = [pd.DataFrame({"zone": np.int32(z), "horizon": h, "target_time": hours,
                          "target": rng.poisson(5, len(hours)).astype("float32")})
            for z in range(1, 264) for h in (1, 24)]  # fmt: skip
    return pd.concat(rows, ignore_index=True).sample(frac=1, random_state=0)  # unordered input


def _groups_matching(path: Path, zone: int | None, horizon: int, lo: str, hi: str) -> int:
    meta = pq.ParquetFile(path).metadata
    names = [meta.schema.column(i).name for i in range(meta.num_columns)]
    hits = 0
    for g in range(meta.num_row_groups):
        st = {n: meta.row_group(g).column(i).statistics for i, n in enumerate(names)}
        z_ok = zone is None or st["zone"].min <= zone <= st["zone"].max
        h_ok = st["horizon"].min <= horizon <= st["horizon"].max
        t_ok = st["target_time"].min <= pd.Timestamp(hi) and st["target_time"].max >= pd.Timestamp(
            lo
        )
        hits += z_ok and h_ok and t_ok
    return hits


def test_forecast_reads_touch_few_row_groups(tmp_path: Path) -> None:
    fc = _frame()
    path = tmp_path / "forecasts.parquet"
    write_forecasts(fc, path)
    meta = pq.ParquetFile(path).metadata
    assert meta.num_rows == len(fc)
    assert max(meta.row_group(g).num_rows for g in range(meta.num_row_groups)) <= FORECAST_ROW_GROUP
    total = meta.num_row_groups
    # One zone, one week (the /forecasts request): one or two small groups.
    assert _groups_matching(path, 161, 1, "2025-01-01", "2025-01-08") <= 2
    # Every zone at one hour (the /forecasts/snapshot request): only that month's groups.
    snapshot = _groups_matching(path, None, 1, "2025-01-15 18:00", "2025-01-15 18:00")
    one_month = math.ceil(263 * 31 * 24 / FORECAST_ROW_GROUP)  # groups holding 1 horizon x January
    assert snapshot <= one_month < total / 3
    # Content is unchanged by the reordering.
    back = pd.read_parquet(path).sort_values(["zone", "horizon", "target_time"], ignore_index=True)
    want = fc.sort_values(["zone", "horizon", "target_time"], ignore_index=True)
    pd.testing.assert_frame_equal(back, want)
