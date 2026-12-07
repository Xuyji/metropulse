"""MLflow tracking (SQLite backend; the file backend is in maintenance mode in MLflow 3).

Install with `uv sync --extra ml --extra tracking`. Runs land in data/mlflow/mlflow.db;
browse with `uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db`.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from metropulse.config import Settings
from metropulse.research import Tracker


def mlflow_tracker(settings: Settings, experiment: str, tags: dict[str, str]) -> Tracker:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as e:  # explicit, not a silent no-op
        raise RuntimeError("MLflow is required for research runs: uv sync --extra tracking") from e
    root = (settings.paths.data_dir / "mlflow").resolve()
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (root / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(experiment)

    def track(run_name: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
        with mlflow.start_run(run_name=run_name, tags=tags):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(metrics)

    return track


def _numbers(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Every numeric leaf of a nested dict, keyed by its dotted path (lists are skipped)."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _numbers(v, key + ".")
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def _tags(settings: Settings, run: dict[str, Any]) -> dict[str, str]:
    return {
        "profile": settings.profile,
        "config_sha256": run["config_sha256"],
        "commit": str(run["commit"]),
    }


def track_reliability(settings: Settings, summary: dict[str, Any]) -> None:
    """One MLflow run per reliability run: actual data, every numeric result in summary.json."""
    track = mlflow_tracker(
        settings, f"metropulse-reliability-{settings.profile}", _tags(settings, summary["run"])
    )
    params = {
        "model_version": summary["version"]["model_version"],
        **summary["splits"],
        "provenance": "actual",
    }
    track("reliability", params, _numbers({"demand": summary["demand"], "wait": summary["wait"],
                                           "runtime_seconds": summary["runtime_seconds"]}))  # fmt: skip


def track_fleet(settings: Settings, meta: dict[str, Any]) -> None:
    """One MLflow run per fleet study: SIMULATED results (tagged so), base-case means per policy."""
    out = settings.paths.reports_dir / "generated" / "synthetic" / settings.profile / "fleet"
    ints = pd.read_csv(out / "policy_intervals.csv")
    base = ints[ints["experiment"] == "base"]
    metrics = dict(
        zip(base["policy"] + "." + base["metric"], base["mean"].astype(float).tolist(), strict=True)
    )
    tags = _tags(settings, meta["run"]) | {"provenance": "simulated"}
    track = mlflow_tracker(settings, f"metropulse-fleet-{settings.profile}", tags)
    track(
        "fleet",
        {**meta["assumptions"], "seed": meta["seed"]},
        metrics | {"runtime_seconds": meta["runtime_seconds"]},
    )
