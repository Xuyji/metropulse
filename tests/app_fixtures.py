"""A complete, tiny artifact set for API and app integration tests (synthetic; never reported)."""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile  # pyshp
import yaml
from pyproj import CRS

from gold_io import write_gold
from metropulse.config import Settings, load_settings
from metropulse.serving import build_serving
from test_research import synthetic_panel

ZONES = range(1, 7)
# Six squares in NY Long Island State Plane feet (EPSG:2263), roughly in Manhattan.
ORIGIN_X, ORIGIN_Y = 985_000.0, 205_000.0


def zones_zip(path: Path) -> Path:
    shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    w = shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POLYGON)
    w.field("LocationID", "N")
    w.field("zone", "C")
    w.field("borough", "C")
    for z in ZONES:
        x, y = ORIGIN_X + 3000 * (z - 1), ORIGIN_Y
        w.poly([[(x, y), (x, y + 3000), (x + 3000, y + 3000), (x + 3000, y), (x, y)]])
        w.record(z, f"Zone {z}", "Manhattan" if z % 2 else "Queens")
    w.close()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("taxi_zones/taxi_zones.shp", shp.getvalue())
        zf.writestr("taxi_zones/taxi_zones.shx", shx.getvalue())
        zf.writestr("taxi_zones/taxi_zones.dbf", dbf.getvalue())
        zf.writestr("taxi_zones/taxi_zones.prj", CRS.from_epsg(2263).to_wkt("WKT1_ESRI"))
    return path


def build(root: Path) -> Settings:
    cfg = root / "configs"
    (cfg / "profiles").mkdir(parents=True)
    real = Path(__file__).parents[1] / "configs"
    (cfg / "base.yaml").write_text((real / "base.yaml").read_text("utf-8"), encoding="utf-8")
    opt = {"od_months": ["2023-04"], "eval_start": "2023-06-05", "eval_days": 2, "sensitivity_days": 1,
           "calibration_weeks": 4, "scenarios": 3, "fleet_multiplier": 1.0, "fleet_multiplier_grid": [1.0],
           "reposition_cost_per_minute": 0.5, "reposition_cost_grid": [0.5], "unmet_penalty": 10.0,
           "max_reposition_minutes": 20, "min_pair_trips": 20, "min_service_ratio": 0.5, "min_service_grid": [0.5],
           "low_volume_threshold": 1.0, "zone_capacity_multiple": 3.0, "demand_shock_grid": [1.0],
           "min_service_penalty": 100.0}  # fmt: skip
    profile = {"data": {"start_month": "2023-01", "end_month": "2023-06", "sample_fraction": 1.0},
               "compute": {"threads": 2, "memory_limit": "2GB"},
               "paths": {"data_dir": (root / "data").as_posix(), "reports_dir": (root / "reports").as_posix()},
               "model": {"train_end": "2023-04-30", "calib_end": "2023-05-31"}, "optimization": opt}  # fmt: skip
    (cfg / "profiles" / "small.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    s = load_settings("small", cfg)
    data, reports = s.paths.data_dir, s.paths.reports_dir / "generated"
    gold = data / "gold" / "small"
    (gold / "research").mkdir(parents=True)
    (gold / "od").mkdir()
    panel = synthetic_panel()
    write_gold(panel, gold / "panel.parquet", "panel")
    zones = pd.DataFrame({"LocationID": list(ZONES), "Borough": ["Manhattan", "Queens"] * 3,
                  "Zone": [f"Zone {z}" for z in ZONES], "service_zone": "Boro Zone"})  # fmt: skip
    write_gold(zones, gold / "zones.parquet", "zones")
    rng = np.random.default_rng(0)
    waits = pd.DataFrame({"zone": rng.choice(list(ZONES), 2000), "license": "HV0003",
                          "request_datetime": pd.Timestamp("2023-03-01"), "wait_s": rng.uniform(0, 1800, 2000)})  # fmt: skip
    write_gold(waits, gold / "wait_sample.parquet", "wait_sample")
    ok = panel[(panel["hour"] >= "2023-06-01") & (panel["status"] == "ok")]
    rows = []
    for h in (1, 6, 24):
        p = ok.assign(horizon=h, target=ok["trips"], target_time=ok["hour"], borough_name="Manhattan",
                      segment="10_50_per_h")  # fmt: skip
        for m, noise in (("seasonal_naive", 4), ("hist_median_4wk", 3), ("negbin_glm", 2.5), ("lgb_tuned", 2),
                         ("lgb_tuned_refit", 2)):  # fmt: skip
            p[m] = np.maximum(p["trips"] + rng.normal(0, noise, len(p)), 0)
        rows.append(p)
    final = pd.concat(rows)[["zone", "horizon", "target_time", "target", "borough_name", "segment", "seasonal_naive",
                             "hist_median_4wk", "negbin_glm", "lgb_tuned", "lgb_tuned_refit"]]  # fmt: skip
    final.to_parquet(gold / "research" / "final_predictions.parquet")
    cv = final.sample(3000, random_state=0)[["horizon", "segment", "target", "lgb_tuned"]]
    cv.to_parquet(gold / "research" / "cv_predictions.parquet")
    pd.DataFrame([(i, j, 50, 8.0 + abs(i - j)) for i in ZONES for j in ZONES],
                 columns=["pu", "dest", "trips", "median_minutes"]).to_parquet(gold / "od" / "od_pairs.parquet")  # fmt: skip
    pd.DataFrame([(i, j, h, 5) for i in ZONES for j in ZONES for h in range(24)],
                 columns=["pu", "dest", "hod", "trips"]).to_parquet(gold / "od" / "od_hourly.parquet")  # fmt: skip
    (gold / "od" / "od_summary.json").write_text(
        json.dumps({"mean_trip_minutes": 18.0, "mean_wait_minutes": 4.0})
    )
    (data / "bronze").mkdir(parents=True)
    zip_path = zones_zip(data / "bronze" / "taxi_zones.zip")
    build_serving(s, zip_path)

    res = reports / "actual" / "small" / "research"
    res.mkdir(parents=True)
    models = ["seasonal_naive", "hist_median_4wk", "negbin_glm", "lgb_tuned"]
    pd.DataFrame([{"horizon": h, "model": m, "n": 10, "mae": 1.0 + i, "wape": 0.1 + 0.02 * i}
                  for h in (1, 6, 24) for i, m in enumerate(models)]).to_csv(res / "final_horizon.csv", index=False)  # fmt: skip
    pd.DataFrame([{"horizon": h, "model": "lgb_tuned", "reference": "seasonal_naive", "ratio": 0.7, "ci_low": 0.6,
                   "ci_high": 0.8, "days": 30} for h in ("all", 1, 6, 24)]).to_csv(res / "final_comparisons.csv", index=False)  # fmt: skip
    pd.DataFrame([{"stress": s_, "model": m, "wape": 0.2} for s_ in ("normal", "thanksgiving")
                  for m in ("seasonal_naive", "lgb_tuned")]).to_csv(res / "final_stress.csv", index=False)  # fmt: skip
    pd.DataFrame([{"zone": z, "model": m, "mae": 1.0, "wape": 0.1 * z} for z in ZONES for m in models]).to_csv(
        res / "final_zone.csv", index=False)  # fmt: skip
    pd.DataFrame([{"borough_name": "Manhattan", "model": m, "n": 5, "mae": 1.0, "wape": 0.1} for m in models]).to_csv(
        res / "final_borough.csv", index=False)  # fmt: skip
    for name in ("cv_horizon", "cv_comparisons"):
        (res / f"{name}.csv").write_text(
            (res / f"final_{name[3:]}.csv").read_text("utf-8"), encoding="utf-8"
        )
    fleet = reports / "synthetic" / "small" / "fleet"
    fleet.mkdir(parents=True)
    pd.DataFrame([{"experiment": e, "policy": p, "metric": m, "mean": 0.2, "ci_low": 0.1, "ci_high": 0.3}
                  for e in ("base", "base_sensitivity_days", "fleet_mult=0.75") for p in ("static_historical", "point_forecast_opt")
                  for m in ("unmet_rate", "repositioning_cost", "low_volume_service_rate", "utilization")]).to_csv(
        fleet / "policy_intervals.csv", index=False)  # fmt: skip
    rel = reports / "actual" / "pilot" / "reliability"
    rel.mkdir(parents=True)
    (rel / "summary.json").write_text(json.dumps({
        "version": {"model_version": "abc123", "lightgbm": "4.7.0"}, "splits": {"train_end": "x"},
        "demand": {"retrain_triggers": [{"kind": "coverage", "fires_at_window": "2023-06-05", "consecutive_windows": 2}]}}))  # fmt: skip
    pd.DataFrame({"window": ["2023-06-05", "2023-06-12"], "coverage": [0.78, 0.83], "anomaly_rate": [0.01, 0.02]}).to_csv(
        rel / "demand_weekly.csv", index=False)  # fmt: skip
    pd.DataFrame({"window": ["2023-06-05"] * 2, "feature": ["y_origin", "city_origin"], "psi": [0.01, 0.3],
                  "missing_share": [0, 0]}).to_csv(rel / "demand_drift.csv", index=False)  # fmt: skip
    pd.DataFrame({"window": ["2023-06-05"], "kind": ["feature_drift"], "value": [0.3], "threshold": [0.25],
                  "severity": ["alert"]}).to_csv(rel / "demand_alerts.csv", index=False)  # fmt: skip
    pd.DataFrame({"target_time": ["2023-06-05 08:00"], "zone_name": ["Zone 1"], "borough_name": ["Manhattan"],
                  "horizon": [1], "target": [99.0], "lower": [1.0], "upper": [5.0], "anomaly_score": [23.5]}).to_csv(
        rel / "demand_anomalies.csv", index=False)  # fmt: skip
    wh = reports / "actual" / "small"
    (wh / "warehouse_run.json").write_text(json.dumps({"monthly": [{"month": "2023-06", "input_rows": 10,
                                                                    "accepted_rows": 9, "rej_invalid_pickup_zone": 1}]}))  # fmt: skip
    (data / "mlflow").mkdir()
    con = sqlite3.connect(data / "mlflow" / "mlflow.db")
    con.executescript("""
        CREATE TABLE experiments (experiment_id INTEGER, name TEXT);
        CREATE TABLE runs (run_uuid TEXT, name TEXT, status TEXT, start_time INTEGER, end_time INTEGER, experiment_id INTEGER);
        CREATE TABLE metrics (key TEXT, value REAL, timestamp INTEGER, run_uuid TEXT);
        INSERT INTO experiments VALUES (1, 'metropulse-research-test');
        INSERT INTO runs VALUES ('r1', 'cv_lgb_tuned_f1', 'FINISHED', 1700000000000, 1700000060000, 1);
        INSERT INTO metrics VALUES ('mae', 11.5, 1, 'r1');""")  # fmt: skip
    con.commit()
    con.close()
    return s
