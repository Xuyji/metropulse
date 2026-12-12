"""Origin-destination aggregates from real trips (od_months, all before the simulation window):
hourly OD flow counts, pair travel times, and the per-vehicle trip capacity they imply."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from metropulse.config import OptimizationConfig, Settings
from metropulse.ingest import bronze_dir
from metropulse.warehouse import MAX_WAIT_S, N_ZONES

Matrix = npt.NDArray[np.float64]


def od_dir(settings: Settings, name: str = "od") -> Path:
    d = settings.paths.data_dir / "gold" / settings.profile / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_od(settings: Settings, bronze: Path | None = None, name: str = "od") -> dict[str, Any]:
    """Aggregate OD counts by hour of day, pair travel minutes, and mean pickup wait."""
    opt = require_optimization(settings)
    src = bronze or bronze_dir(settings)
    files = [src / f"{settings.data.dataset}_tripdata_{m}.parquet" for m in opt.od_months]
    if missing := [f.name for f in files if not f.exists()]:
        raise FileNotFoundError(f"bronze files missing for od_months: {missing}")
    con = duckdb.connect()
    con.execute(f"SET threads={settings.compute.threads}; SET enable_progress_bar=false")
    file_list = ", ".join(f"'{f.as_posix()}'" for f in files)
    con.execute(f"""
        CREATE VIEW t AS SELECT PULocationID::INT AS pu, DOLocationID::INT AS do_,
               hour(pickup_datetime) AS hod, trip_time / 60.0 AS minutes,
               epoch(pickup_datetime - request_datetime) AS wait_s
        FROM read_parquet([{file_list}])
        WHERE PULocationID BETWEEN 1 AND {N_ZONES} AND DOLocationID BETWEEN 1 AND {N_ZONES}
          AND trip_time BETWEEN 60 AND 10800 AND dropoff_datetime >= pickup_datetime""")
    hourly = con.execute("SELECT pu, do_ AS dest, hod, count(*) AS trips FROM t GROUP BY ALL").df()
    pairs = con.execute(
        "SELECT pu, do_ AS dest, count(*) AS trips, median(minutes) AS median_minutes FROM t GROUP BY ALL"
    ).df()
    stats = con.execute(f"""SELECT count(*) AS trips, avg(minutes) AS mean_trip_minutes,
        avg(wait_s) FILTER (WHERE wait_s BETWEEN 0 AND {MAX_WAIT_S}) / 60 AS mean_wait_minutes
        FROM t""").df().iloc[0]  # fmt: skip
    out = od_dir(settings, name)
    hourly.to_parquet(out / "od_hourly.parquet")
    pairs.to_parquet(out / "od_pairs.parquet")
    summary = {
        "od_months": list(opt.od_months),
        "trips": int(stats["trips"]),
        "mean_trip_minutes": float(stats["mean_trip_minutes"]),
        "mean_wait_minutes": float(stats["mean_wait_minutes"]),
        "observed_pairs": len(pairs),
    }
    (out / "od_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def require_optimization(settings: Settings) -> OptimizationConfig:
    if settings.optimization is None:
        raise ValueError(f"profile {settings.profile!r} has no `optimization:` section")
    return settings.optimization


@dataclass(frozen=True)
class Network:
    """Zone-level inputs for the simulator; index i = zone id - 1."""

    travel_minutes: Matrix  # (Z, Z); observed median or borough-pair fallback
    observed: npt.NDArray[np.bool_]  # (Z, Z) pair has >= min_pair_trips trips
    flow: Matrix  # (24, Z, Z) P(destination | origin, hour of day); rows sum to 1
    trips_per_vehicle_hour: float  # 60 / (mean trip minutes + mean pickup wait minutes)
    borough: npt.NDArray[np.str_]  # (Z,)

    @property
    def zones(self) -> int:
        return int(self.travel_minutes.shape[0])


def load_network(settings: Settings, zones: pd.DataFrame, name: str = "od") -> Network:
    opt = require_optimization(settings)
    d = od_dir(settings, name)
    pairs = pd.read_parquet(d / "od_pairs.parquet")
    hourly = pd.read_parquet(d / "od_hourly.parquet")
    summary = json.loads((d / "od_summary.json").read_text("utf-8"))
    return make_network(pairs, hourly, summary, zones, opt.min_pair_trips)


def make_network(pairs: pd.DataFrame, hourly: pd.DataFrame, summary: dict[str, Any],
                 zones: pd.DataFrame, min_pair_trips: int) -> Network:  # fmt: skip
    z = N_ZONES
    boro = (
        zones.set_index("LocationID")["Borough"]
        .reindex(range(1, z + 1))
        .fillna("Unknown")
        .to_numpy(str)
    )
    tt = np.full((z, z), np.nan)
    ok = pairs["trips"] >= min_pair_trips
    p = pairs[ok]
    tt[p["pu"].to_numpy() - 1, p["dest"].to_numpy() - 1] = p["median_minutes"].to_numpy()
    observed = ~np.isnan(tt)
    # Fallback for sparse pairs: median of observed pair medians between the two boroughs.
    pb = pairs.assign(bo=boro[pairs["pu"].to_numpy() - 1], bd=boro[pairs["dest"].to_numpy() - 1])
    bmed = pb.groupby(["bo", "bd"])["median_minutes"].median()
    overall = float(pairs["median_minutes"].median())
    for i in range(z):
        for j in np.flatnonzero(np.isnan(tt[i])):
            tt[i, j] = float(bmed.get((boro[i], boro[j]), overall))
    flow = np.zeros((24, z, z))
    np.add.at(flow, (hourly["hod"].to_numpy(), hourly["pu"].to_numpy() - 1, hourly["dest"].to_numpy() - 1),
              hourly["trips"].to_numpy(float))  # fmt: skip
    rows = flow.sum(axis=2, keepdims=True)
    eye = np.broadcast_to(np.eye(z), flow.shape)
    flow = np.where(rows > 0, flow / np.where(rows > 0, rows, 1), eye)  # no trips seen: stay put
    cap = 60.0 / (summary["mean_trip_minutes"] + summary["mean_wait_minutes"])
    return Network(tt, observed, flow, cap, boro)
