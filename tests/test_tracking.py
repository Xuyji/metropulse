"""MLflow tracking writes real runs to a SQLite store under the profile's data dir."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from metropulse.config import Settings
from metropulse.tracking import _numbers, track_fleet

pytest.importorskip("mlflow")


def test_numbers_flattens_numeric_leaves_only() -> None:
    d = {"a": 1, "b": {"c": 2.5, "d": "x", "e": [1, 2], "f": True}}
    assert _numbers(d) == {"a": 1.0, "b.c": 2.5}


def test_fleet_run_is_logged_and_tagged_simulated(synth_settings: Settings, tmp_path: Path) -> None:
    s = synth_settings.model_copy(update={"paths": synth_settings.paths.model_copy(
        update={"data_dir": tmp_path / "data", "reports_dir": tmp_path / "reports"})})  # fmt: skip
    out = s.paths.reports_dir / "generated" / "synthetic" / s.profile / "fleet"
    out.mkdir(parents=True)
    pd.DataFrame({"experiment": ["base", "cost=2"], "policy": ["proportional"] * 2,
                  "metric": ["unmet_rate"] * 2, "mean": [0.1, 0.2]}).to_csv(out / "policy_intervals.csv", index=False)  # fmt: skip
    meta = {"assumptions": {"fleet_multiplier": 1.0}, "seed": 7, "runtime_seconds": 1.5,
            "run": {"config_sha256": "abc", "commit": None}}  # fmt: skip
    track_fleet(s, meta)
    con = sqlite3.connect(s.paths.data_dir / "mlflow" / "mlflow.db")
    metrics = dict(con.execute("SELECT key, value FROM latest_metrics").fetchall())
    tags = dict(con.execute("SELECT key, value FROM tags").fetchall())
    con.close()
    assert metrics == {"proportional.unmet_rate": 0.1, "runtime_seconds": 1.5}  # base case only
    assert tags["provenance"] == "simulated" and tags["config_sha256"] == "abc"
