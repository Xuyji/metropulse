"""Graph features for Phase 1 (ADR-0013): weighted neighbour aggregates known at the origin hour.

Two graphs over the 263 zones:
- geographic: the k nearest zone centroids, equal weights (experiments.neighbor_matrix);
- flow: W[z, j] = share of trips ending in z that started in j (j != z), counted over
  2023-01..2023-03, months that precede every test window. It describes where a zone's arriving
  riders come from, so W @ y(origin) is the "upstream" demand flowing towards the zone.

A neighbour without data at an hour is left out of its weighted mean, never counted as zero.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from metropulse.features import wide

FLOW_MONTHS = ("2023-01", "2023-02", "2023-03")
N_ZONES = 263


def flow_matrix(bronze: Path, months: tuple[str, ...] = FLOW_MONTHS) -> np.ndarray:
    """Row-normalized upstream weights, zones 1..263 in order; self-flows excluded."""
    files = ", ".join(f"'{(bronze / f'fhvhv_tripdata_{m}.parquet').as_posix()}'" for m in months)
    od = duckdb.sql(f"""
        SELECT PULocationID AS src, DOLocationID AS dst, count(*) AS n
        FROM read_parquet([{files}])
        WHERE PULocationID BETWEEN 1 AND {N_ZONES} AND DOLocationID BETWEEN 1 AND {N_ZONES}
          AND PULocationID <> DOLocationID
        GROUP BY ALL""").df()
    w = np.zeros((N_ZONES, N_ZONES))
    w[od["dst"].to_numpy() - 1, od["src"].to_numpy() - 1] = od["n"].to_numpy(float)
    totals = w.sum(axis=1, keepdims=True)
    return np.divide(w, totals, out=np.zeros_like(w), where=totals > 0)


def weighted_features(panel: pd.DataFrame, w: np.ndarray, prefix: str) -> pd.DataFrame:
    """Weighted neighbour means of trips at the origin hour and over the last 24 h, long by
    (origin, zone); w is over zones 1..263 in order."""
    zones = list(range(1, N_ZONES + 1))
    y = wide(panel, "trips").reindex(columns=zones).astype("float64")
    out = {}
    for name, mat in (
        (f"{prefix}_y_origin", y),
        (f"{prefix}_y_roll24", y.rolling(24, min_periods=1).mean()),
    ):
        v = mat.to_numpy()
        present = ~np.isnan(v)
        num = np.nan_to_num(v) @ w.T
        den = present.astype(float) @ w.T
        out[name] = pd.DataFrame(np.where(den > 0, num / np.maximum(den, 1e-12), np.nan),
                                 index=y.index, columns=zones).astype("float32")  # fmt: skip
    long = pd.concat({k: v.stack(future_stack=True) for k, v in out.items()}, axis=1)
    long.index.names = ["origin", "zone"]
    return long.reset_index()
