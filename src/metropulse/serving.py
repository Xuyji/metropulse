"""Build compact, app-ready artifacts from computed results (`metropulse --profile study serving`).

Nothing here is invented: every file is a re-aggregation of the warehouse panel, the research
predictions, or the TLC taxi-zone shapefile, and the manifest records each input's SHA-256 and the
provenance class the app must display (historical / forecast / evaluation / simulated).
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from metropulse.config import Settings
from metropulse.contracts import check
from metropulse.ingest import download, sha256
from metropulse.ops import atomic_dir, log, run_metadata

ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
FORECAST_COLS = ["seasonal_naive", "hist_median_4wk", "negbin_glm", "lgb_tuned", "lgb_tuned_refit"]
INTERVAL = (0.1, 0.9)  # nominal 80% band
FORECAST_ROW_GROUP = 16_384  # ~22 zones x one month per group


def zones_geojson(zip_path: Path) -> dict[str, Any]:
    """Taxi-zone polygons reprojected from the shapefile's CRS (NY State Plane) to WGS84."""
    import shapefile  # pyshp
    from pyproj import CRS, Transformer

    with zipfile.ZipFile(zip_path) as zf:

        def member(ext: str) -> bytes:
            name = next(n for n in zf.namelist() if n.lower().endswith(ext))
            return zf.read(name)

        prj = member(".prj").decode("utf-8", errors="replace")
        reader = shapefile.Reader(shp=io.BytesIO(member(".shp")), shx=io.BytesIO(member(".shx")),
                                  dbf=io.BytesIO(member(".dbf")))  # fmt: skip
        fields = [f[0] for f in reader.fields[1:]]
        for need in ("LocationID", "zone", "borough"):
            if need not in fields:
                raise ValueError(f"taxi zone shapefile lacks field {need!r}; found {fields}")
        to_wgs = Transformer.from_crs(CRS.from_wkt(prj), "EPSG:4326", always_xy=True)
        features = []
        for rec in reader.iterShapeRecords():
            props = dict(zip(fields, rec.record, strict=True))
            parts = [*rec.shape.parts, len(rec.shape.points)]
            rings = []
            for a, b in itertools.pairwise(parts):
                xs, ys = zip(*rec.shape.points[a:b], strict=True)
                lon, lat = to_wgs.transform(xs, ys)
                rings.append([[round(x, 5), round(y, 5)] for x, y in zip(lon, lat, strict=True)])
            features.append({"type": "Feature",
                             "properties": {"LocationID": int(props["LocationID"]), "zone": str(props["zone"]),
                                            "borough": str(props["borough"])},
                             "geometry": {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}})  # fmt: skip
    return {"type": "FeatureCollection", "features": features}


def interval_calibration(
    cv: pd.DataFrame, final: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """80% band for the tuned model from residual quantiles on the *development* selection folds,
    per horizon x volume segment, then applied to the final period. Coverage on the final period
    is measured, not assumed (residuals are not exchangeable over time)."""
    res = cv.assign(r=cv["target"] - cv["lgb_tuned"])
    q = res.groupby(["horizon", "segment"])["r"].quantile(np.array(INTERVAL)).unstack()
    q.columns = ["q_lo", "q_hi"]
    out = final.join(q, on=["horizon", "segment"])
    if (missing := out.loc[out["q_lo"].isna(), ["horizon", "segment"]].drop_duplicates()).size:
        # A zero-width band would silently claim certainty; refuse instead.
        raise ValueError(
            f"no CV residuals for horizon x segment groups: {missing.to_dict('records')}"
        )
    out["lo"] = np.maximum(out["lgb_tuned"] + out["q_lo"], 0).astype("float32")
    out["hi"] = (out["lgb_tuned"] + out["q_hi"]).astype("float32")
    covered = (out["target"] >= out["lo"]) & (out["target"] <= out["hi"])
    calib = {
        "method": "residual quantiles of lgb_tuned on CV selection folds (development data), per horizon x segment",
        "nominal": INTERVAL[1] - INTERVAL[0],
        "observed_coverage_final": float(covered.mean()),
        "observed_by_horizon": {str(k): float(v) for k, v in covered.groupby(out["horizon"]).mean().items()},
        "observed_by_segment": {str(k): float(v) for k, v in covered.groupby(out["segment"]).mean().items()},
        "mean_width": float((out["hi"] - out["lo"]).mean()),
        "quantiles": {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): [float(v.iloc[0]), float(v.iloc[1])]
                      for k, v in q.iterrows()},
    }  # fmt: skip
    return out.drop(columns=["q_lo", "q_hi"]), calib


def write_forecasts(fc: pd.DataFrame, path: Path) -> None:
    """Rows ordered by (horizon, calendar month, zone, time); each month is split into row groups
    of FORECAST_ROW_GROUP rows that never cross a month. The API reads either one zone over
    <= 31 days (1-2 small groups) or every zone at one hour (one month's groups), and the Parquet
    min/max statistics skip the rest instead of decoding the whole file (docs/benchmarks.md)."""
    month = fc["target_time"].dt.to_period("M")
    fc = fc.assign(_m=month).sort_values(
        ["horizon", "_m", "zone", "target_time"], ignore_index=True
    )
    schema = pa.Schema.from_pandas(fc.drop(columns="_m"), preserve_index=False)
    with pq.ParquetWriter(path, schema) as writer:
        for _, part in fc.groupby(["horizon", "_m"], sort=True):
            table = pa.Table.from_pandas(
                part.drop(columns="_m"), schema=schema, preserve_index=False
            )
            writer.write_table(table, row_group_size=FORECAST_ROW_GROUP)


def build_serving(settings: Settings, zones_zip: Path | None = None) -> dict[str, Any]:
    """Rebuild data/serving/<profile>/ as a whole: a failed build leaves the previous one served."""
    with atomic_dir(settings.paths.data_dir / "serving" / settings.profile) as out:
        result = _write_serving(settings, out, zones_zip)
    log("serving.built", profile=settings.profile, **result)
    return result


def _write_serving(settings: Settings, out: Path, zones_zip: Path | None) -> dict[str, Any]:
    gold = settings.paths.data_dir / "gold" / settings.profile
    research = gold / "research"
    sources: dict[str, str] = {}

    def src(p: Path) -> Path:
        sources[str(p.relative_to(settings.paths.data_dir))] = sha256(p)
        return p

    if zones_zip is None:
        zones_zip = settings.paths.data_dir / "bronze" / "taxi_zones.zip"
        if not zones_zip.exists():
            download(ZONES_URL, zones_zip)
    (out / "zones.geojson").write_text(json.dumps(zones_geojson(src(zones_zip))), encoding="utf-8")

    panel = pd.read_parquet(src(check("panel", gold / "panel.parquet")))
    zones = pd.read_parquet(src(check("zones", gold / "zones.parquet")))
    ok = panel[panel["status"] == "ok"].copy()
    ok["month"] = ok["hour"].dt.strftime("%Y-%m")
    ok["borough"] = ok["zone"].map(zones.set_index("LocationID")["Borough"]).fillna("Unknown")
    ok.groupby(["month", "borough"])["trips"].sum().reset_index().to_parquet(
        out / "monthly_volume.parquet"
    )
    ok["year"] = ok["hour"].dt.year
    ok["hod"] = ok["hour"].dt.hour
    prof = ok.groupby(["year", "zone", "hod"]).agg(
        mean_trips=("trips", "mean"), wait_p50=("wait_p50", "median")
    )
    prof.reset_index().to_parquet(out / "zone_hour_profile.parquet")
    zs = ok.groupby(["year", "zone"]).agg(mean_trips=("trips", "mean"), total_trips=("trips", "sum"),
                                          zero_share=("trips", lambda s: float((s == 0).mean())))  # fmt: skip
    zs.reset_index().to_parquet(out / "zone_stats.parquet")

    waits = pd.read_parquet(
        src(check("wait_sample", gold / "wait_sample.parquet")), columns=["zone", "wait_s"]
    )
    # 1-minute bins, 0-59 (valid waits are <= 3600 s; 60:00 falls in the last bin)
    hist = (
        waits.assign(minute=np.clip(waits["wait_s"] // 60, 0, 59).astype(int))
        .groupby(["zone", "minute"])
        .size()
    )
    hist.rename("trips").reset_index().to_parquet(out / "wait_histogram.parquet")
    waits.groupby("zone")["wait_s"].quantile(np.array([0.1, 0.25, 0.5, 0.75, 0.9])).unstack().add_prefix("p").reset_index().to_parquet(
        out / "wait_quantiles.parquet")  # fmt: skip

    final = pd.read_parquet(src(research / "final_predictions.parquet"),
                            columns=["zone", "horizon", "target_time", "target", "borough_name", "segment", *FORECAST_COLS])  # fmt: skip
    cv = pd.read_parquet(
        src(research / "cv_predictions.parquet"),
        columns=["horizon", "segment", "target", "lgb_tuned"],
    )
    fc, calib = interval_calibration(cv, final)
    for col in FORECAST_COLS:
        fc[col] = fc[col].astype("float32")
    write_forecasts(fc, out / "forecasts.parquet")
    (out / "interval_calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")

    manifest = {
        "profile": settings.profile,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run": run_metadata(settings),
        "sources_sha256": sources,
        "artifacts": {
            "zones.geojson": "reference: TLC taxi-zone shapefile, reprojected to WGS84",
            "monthly_volume.parquet": "historical: completed trips per month and borough",
            "zone_hour_profile.parquet": "historical: mean trips and median wait per zone, year, hour of day",
            "zone_stats.parquet": "historical: per zone and year",
            "wait_histogram.parquet": "historical: request-to-pickup minutes, completed trips (sample)",
            "wait_quantiles.parquet": "historical: wait-time quantiles per zone (seconds)",
            "forecasts.parquet": "forecast: final-test predictions (2025) with actuals and an 80% band",
            "interval_calibration.json": "evaluation: how the band was built and its observed coverage",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"rows_forecasts": len(fc), "coverage_final": calib["observed_coverage_final"],
            "fingerprint": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:12]}  # fmt: skip
