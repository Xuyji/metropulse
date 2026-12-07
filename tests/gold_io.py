"""Write test frames as gold Parquet with the warehouse's exact schema (metropulse.contracts)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from metropulse.contracts import SCHEMAS


def write_gold(df: pd.DataFrame, path: Path, table: str) -> None:
    """Cast to the contract schema; columns the test frame lacks are written as nulls."""
    types = {"int32": pa.int32(), "int64": pa.int64(), "double": pa.float64(), "string": pa.string(),
             "timestamp[us]": pa.timestamp("us")}  # fmt: skip
    schema = pa.schema([(c, types[t]) for c, t in SCHEMAS[table].items()])
    full = df.reindex(columns=schema.names)
    pq.write_table(pa.Table.from_pandas(full, preserve_index=False).cast(schema), path)
