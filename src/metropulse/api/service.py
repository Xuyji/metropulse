"""Read-only access to computed artifacts, shared by the API routes (and so by the app).

Profiles: METROPULSE_PROFILE (default "study") for data, research and fleet artifacts;
METROPULSE_RELIABILITY_PROFILE (default "pilot") for the monitoring run shown on ML Observability.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metropulse.api.schemas import ScenarioRequest
from metropulse.config import Settings, load_settings


class ArtifactMissing(FileNotFoundError):
    """An expected computed artifact is absent; the message says how to build it."""


# Whitelisted tables (name -> (relative path under reports/generated, provenance)).
TABLES: dict[str, tuple[str, str]] = {
    **{f"{stage}_{by}": (f"actual/{{p}}/research/{stage}_{by}.csv", "evaluation")
       for stage in ("cv", "final")
       for by in ("overall", "horizon", "borough", "segment", "stress", "zone", "comparisons", "mase",
                  "hierarchy", "log_score")},
    "final_month": ("actual/{p}/research/final_month.csv", "evaluation"),
    "final_week": ("actual/{p}/research/final_week.csv", "evaluation"),
    "final_shap": ("actual/{p}/research/final_shap.csv", "evaluation"),
    "ablation": ("actual/{p}/research/ablation.csv", "evaluation"),
    "tuning_summary": ("actual/{p}/research/tuning_summary.csv", "evaluation"),
    "cv_timings": ("actual/{p}/research/cv_timings.csv", "evaluation"),
    "eda_segments": ("actual/{p}/research/eda_segments.csv", "historical"),
    "eda_acf_city": ("actual/{p}/research/eda_acf_city.csv", "historical"),
    "fleet_intervals": ("synthetic/{p}/fleet/policy_intervals.csv", "simulated"),
    "fleet_days": ("synthetic/{p}/fleet/policy_days.csv", "simulated"),
    "fleet_solver": ("synthetic/{p}/fleet/solver_diagnostics.csv", "simulated"),
    # Phases 1-7 (ADR-0013..0019) on the extended profile ({e})
    "phase1_comparisons": ("actual/{e}/phase1/select_comparisons.csv", "evaluation"),
    "phase1_accuracy": ("actual/{e}/phase1/select_accuracy.csv", "evaluation"),
    "phase1_costs": ("actual/{e}/phase1/select_costs.csv", "evaluation"),
    "phase1_drift_monthly": ("actual/{e}/phase1/drift_monthly_mae.csv", "evaluation"),
    "phase2_comparisons": ("actual/{e}/phase2/ablation_comparisons.csv", "evaluation"),
    "phase2_accuracy": ("actual/{e}/phase2/ablation_accuracy.csv", "evaluation"),
    "phase3_event_study": ("actual/{e}/phase3/event_study.csv", "evaluation"),
    "phase3_weekly_groups": ("actual/{e}/phase3/weekly_groups.csv", "historical"),
    "phase3_its": ("actual/{e}/phase3/its.csv", "evaluation"),
    "phase3_yoy_by_flow": ("actual/{e}/phase3/yoy_by_flow_class.csv", "historical"),
    "phase3_charge_by_class": ("actual/{e}/phase3/charge_by_od_class_2025.csv", "historical"),
    "phase3_speeds": ("actual/{e}/phase3/mta_monthly_speeds.csv", "historical"),
    "phase4_overall": ("actual/{e}/phase4/overall.csv", "evaluation"),
    "phase4_slices": ("actual/{e}/phase4/slice_metrics.csv", "evaluation"),
    "phase4_anomaly_rates": ("actual/{e}/phase4/anomaly_flag_rates.csv", "evaluation"),
    "phase4_anomaly_injection": ("actual/{e}/phase4/anomaly_injection_SIMULATED.csv", "simulated"),
    "phase4_tradeoff_points": ("actual/{e}/phase4/tradeoff_point_models.csv", "evaluation"),
    "phase5_summary": ("synthetic/{e}/phase5/summary.csv", "simulated"),
    "phase5_stress_summary": ("synthetic/{e}/phase5/stress_summary.csv", "simulated"),
    "phase5_hypotheses": ("synthetic/{e}/phase5/hypotheses.csv", "simulated"),
    "phase5_pareto": ("synthetic/{e}/phase5/pareto.csv", "simulated"),
    "phase5_ladder": ("synthetic/{e}/phase5/ladder.csv", "simulated"),
}  # fmt: skip

# The command that builds each phase's artifacts (shown when one is missing)
PHASE_COMMANDS = {
    "phase1": "metropulse --profile {e} phase1 --stage select (then --stage drift)",
    "phase2": "metropulse --profile {e} phase2 --stage ablate",
    "phase3": "metropulse --profile {e} policy --stage analyse",
    "phase4": "metropulse --profile {e} phase4 --stage evaluate (then anomaly, tradeoff)",
    "phase5": "metropulse --profile {e} phase5 --stage analyse",
}
PHASE_SUMMARIES = {
    "phase1": ["actual/{e}/phase1/select_summary.json", "actual/{e}/phase1/drift_summary.json"],
    "phase2": ["actual/{e}/phase2/phase2_summary.json"],
    "phase3": ["actual/{e}/phase3/phase3_results.json"],
    "phase4": ["actual/{e}/phase4/phase4_summary.json", "actual/{e}/phase4/anomaly_summary.json",
               "actual/{e}/phase4/tradeoff_summary.json"],
    "phase5": ["synthetic/{e}/phase5/phase5_summary.json"],
}  # fmt: skip


class Store:
    def __init__(
        self, settings: Settings | None = None, reliability_profile: str | None = None
    ) -> None:
        self.settings = settings or load_settings(os.environ.get("METROPULSE_PROFILE", "study"))
        self.reliability_profile = reliability_profile or os.environ.get(
            "METROPULSE_RELIABILITY_PROFILE", "pilot"
        )
        p = self.settings.profile
        self.data = self.settings.paths.data_dir
        self.reports = self.settings.paths.reports_dir / "generated"
        self.serving = self.data / "serving" / p
        self.gold = self.data / "gold" / p
        self.research = self.reports / "actual" / p / "research"
        self.fleet = self.reports / "synthetic" / p / "fleet"
        self.reliability = self.reports / "actual" / self.reliability_profile / "reliability"
        self.monitoring_profile = os.environ.get("METROPULSE_MONITORING_PROFILE", "extended")
        self.phase6 = self.reports / "actual" / self.monitoring_profile / "phase6"

    # ---- plumbing -------------------------------------------------------------------------
    def _need(self, path: Path, how: str) -> Path:
        if not path.exists():
            raise ArtifactMissing(
                f"{path.name} not found under {self.rel(path.parent)}; build it with `{how}`"
            )
        return path

    def rel(self, path: Path) -> str:
        for root in (self.data, self.settings.paths.reports_dir):
            try:
                return path.relative_to(root.parent).as_posix()
            except ValueError:
                continue
        return path.name

    def availability(self) -> dict[str, bool]:
        p = self.settings.profile
        return {
            "serving": (self.serving / "manifest.json").exists(),
            "panel": (self.gold / "panel.parquet").exists(),
            "od": (self.gold / "od" / "od_pairs.parquet").exists(),
            "research": (self.research / "final_horizon.csv").exists(),
            "fleet": (self.fleet / "policy_intervals.csv").exists(),
            "reliability": (self.reliability / "summary.json").exists(),
            "mlflow": (self.data / "mlflow" / "mlflow.db").exists(),
            f"warehouse_run_{p}": (self.reports / "actual" / p / "warehouse_run.json").exists(),
        }

    @cached_property
    def manifest(self) -> dict[str, Any]:
        path = self._need(
            self.serving / "manifest.json", f"metropulse --profile {self.settings.profile} serving"
        )
        loaded: dict[str, Any] = json.loads(path.read_text("utf-8"))
        return loaded

    # ---- reference ------------------------------------------------------------------------
    @cached_property
    def zones(self) -> pd.DataFrame:
        z = pd.read_parquet(self._need(self.gold / "zones.parquet", "metropulse warehouse"))
        return z.rename(columns={"LocationID": "zone_id", "Zone": "zone", "Borough": "borough"})

    @cached_property
    def geojson(self) -> dict[str, Any]:
        path = self._need(
            self.serving / "zones.geojson", f"metropulse --profile {self.settings.profile} serving"
        )
        loaded: dict[str, Any] = json.loads(path.read_text("utf-8"))
        return loaded

    # ---- historical -----------------------------------------------------------------------
    def serving_table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(
            self._need(self.serving / name, f"metropulse --profile {self.settings.profile} serving")
        )

    def zone_stats(self, year: int, hour: int | None) -> pd.DataFrame:
        if hour is None:
            s = self.serving_table("zone_stats.parquet")
            s = s[s["year"] == year]
            prof = self.serving_table("zone_hour_profile.parquet")
            w = prof[prof["year"] == year].groupby("zone")["wait_p50"].median()
            return s.assign(median_wait=s["zone"].map(w))
        prof = self.serving_table("zone_hour_profile.parquet")
        p = prof[(prof["year"] == year) & (prof["hod"] == hour)]
        return p.rename(columns={"wait_p50": "median_wait"}).assign(zero_share=np.nan)

    def history(self, zone: int, start: datetime, end: datetime) -> pd.DataFrame:
        path = self._need(self.gold / "panel.parquet", "metropulse warehouse")
        df = pd.read_parquet(
            path, columns=["zone", "hour", "status", "trips"], filters=[("zone", "==", zone)]
        )
        df = df[(df["hour"] >= start) & (df["hour"] < end)]
        return df.assign(trips=df["trips"].where(df["status"] == "ok"))

    def waits(self, zone: int) -> tuple[list[int], dict[str, float], int]:
        raw = self.serving_table("wait_histogram.parquet")
        h = raw[raw["zone"] == zone].set_index("minute")["trips"].reindex(range(60), fill_value=0)
        q = self.serving_table("wait_quantiles.parquet")
        row = q[q["zone"] == zone]
        quant = (
            {}
            if row.empty
            else {str(k): float(v) for k, v in row.drop(columns="zone").iloc[0].items()}
        )
        return [int(v) for v in h.to_numpy()], quant, int(h.sum())

    def flows(self, origin: int | None, top: int) -> pd.DataFrame:
        pairs = pd.read_parquet(self._need(self.gold / "od" / "od_pairs.parquet",
                                           f"metropulse --profile {self.settings.profile} fleet"))  # fmt: skip
        if origin is not None:
            pairs = pairs[pairs["pu"] == origin]
        pairs = pairs[pairs["pu"] != pairs["dest"]]
        return pairs.sort_values("trips", ascending=False).head(top)

    # ---- forecasts and evaluation ------------------------------------------------------------
    def forecasts(self, zone: int, horizon: int, start: datetime, end: datetime) -> pd.DataFrame:
        path = self._need(
            self.serving / "forecasts.parquet",
            f"metropulse --profile {self.settings.profile} serving",
        )
        df = pd.read_parquet(path, filters=[("zone", "==", zone), ("horizon", "==", horizon)])
        return df[(df["target_time"] >= start) & (df["target_time"] < end)].sort_values(
            "target_time"
        )

    def snapshot(self, target_time: datetime, horizon: int) -> pd.DataFrame:
        path = self._need(
            self.serving / "forecasts.parquet",
            f"metropulse --profile {self.settings.profile} serving",
        )
        return pd.read_parquet(
            path,
            filters=[("target_time", "==", pd.Timestamp(target_time)), ("horizon", "==", horizon)],
        )

    def forecast_range(self) -> tuple[datetime, datetime]:
        df = pd.read_parquet(
            self._need(self.serving / "forecasts.parquet", "metropulse serving"),
            columns=["target_time"],
        )
        return df["target_time"].min().to_pydatetime(), df["target_time"].max().to_pydatetime()

    def interval_calibration(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(
            self._need(self.serving / "interval_calibration.json", "metropulse serving").read_text(
                "utf-8"
            )
        )
        return loaded

    def table(self, name: str) -> tuple[pd.DataFrame, str, str]:
        if name not in TABLES:
            raise KeyError(name)
        rel, prov = TABLES[name]
        path = self.reports / rel.format(p=self.settings.profile, e=self.monitoring_profile)
        phase = name.split("_", 1)[0]
        if phase in PHASE_COMMANDS:
            command = PHASE_COMMANDS[phase].format(e=self.monitoring_profile)
        else:
            command = f"metropulse --profile {self.settings.profile} " + (
                "research" if "research" in rel else "fleet"
            )
        return (
            pd.read_csv(self._need(path, command)),
            prov,
            self.rel(path),
        )

    # ---- model health -----------------------------------------------------------------------
    def model_health(self) -> dict[str, Any]:
        rel = self.reliability
        summary = json.loads(
            self._need(
                rel / "summary.json", f"metropulse --profile {self.reliability_profile} reliability"
            ).read_text("utf-8")
        )
        versions = [{"model": "reliability quantile LightGBM", "profile": self.reliability_profile,
                     "model_version": summary["version"]["model_version"],
                     "lightgbm": summary["version"]["lightgbm"], "splits": json.dumps(summary["splits"])}]  # fmt: skip
        best = self.research / "best_params.json"
        if best.exists():
            b = json.loads(best.read_text("utf-8"))
            run = (
                json.loads((self.research / "run.json").read_text("utf-8"))
                if (self.research / "run.json").exists()
                else {}
            )
            versions.append({"model": "study tuned LightGBM", "profile": self.settings.profile,
                             "model_version": f"trial {b['best_trial']}", "lightgbm": json.dumps(b["best_params"]),
                             "splits": f"data {run.get('data_fingerprint', 'n/a')}"})  # fmt: skip
        dq = []
        for prof in sorted({self.settings.profile, self.reliability_profile}):
            p = self.reports / "actual" / prof / "warehouse_run.json"
            if p.exists():
                w = json.loads(p.read_text("utf-8"))
                for m in w["monthly"]:
                    dq.append({"profile": prof, **m})
        return {
            "versions": versions,
            "weekly": pd.read_csv(rel / "demand_weekly.csv").to_dict("records"),
            "drift": pd.read_csv(rel / "demand_drift.csv").to_dict("records"),
            "alerts": pd.read_csv(rel / "demand_alerts.csv").to_dict("records"),
            "triggers": summary["demand"]["retrain_triggers"],
            "anomalies": pd.read_csv(rel / "demand_anomalies.csv").head(200).to_dict("records"),
            "data_quality": dq,
            "experiments": self.experiments(),
            "sources": [self.rel(rel / "summary.json"), self.rel(rel / "demand_weekly.csv")],
        }

    def phases(self) -> dict[str, Any]:
        """Each phase's decision summary, or what is missing and the command that builds it."""
        out: dict[str, Any] = {}
        for phase, rels in PHASE_SUMMARIES.items():
            paths = [self.reports / r.format(e=self.monitoring_profile) for r in rels]
            found = {}
            for p in paths:
                if p.exists():
                    d = json.loads(p.read_text("utf-8"))
                    d.pop("run", None)  # run metadata (machine, environment) stays in the file
                    found[p.stem] = d
            out[phase] = {"available": bool(found), "summaries": found,
                          "sources": [self.rel(p) for p in paths if p.exists()],
                          "command": PHASE_COMMANDS[phase].format(e=self.monitoring_profile)}  # fmt: skip
        holdout = (
            self.reports / "actual" / self.monitoring_profile / "phase1" / "holdout_started.json"
        )
        out["holdout"] = {"started": holdout.exists(),
                          "note": "The 2026 holdout is scored once, after every choice is frozen (ADR-0013)."}  # fmt: skip
        return out

    def reproducibility(self) -> dict[str, Any]:
        """Reproduction checks, the latest benchmark environment, the lineage registry and the
        holdout status: what a reader needs to rerun or audit a number."""
        from metropulse import lineage

        reps = sorted(
            (self.reports / "reproduction").glob("*/reproduction.json"),
            key=lambda p: p.stat().st_mtime,
        )
        repro = []
        for p in reps:
            d = json.loads(p.read_text("utf-8"))
            repro.append({k: d.get(k) for k in ("run_commit", "compared_at_commit", "run_dirty", "compared_dirty",
                                                 "best_params_identical", "tables_compared", "tables_identical")}
                         | {"source": self.rel(p)})  # fmt: skip
        benches = sorted(
            (self.reports / "benchmarks").glob("*/environment.json"),
            key=lambda p: p.stat().st_mtime,
        )
        env = json.loads(benches[-1].read_text("utf-8")) if benches else None
        if env:
            env = {
                k: env.get(k)
                for k in (
                    "cpu",
                    "logical_cpus",
                    "ram_gb",
                    "platform",
                    "python",
                    "packages",
                    "commit",
                )
            }
        nodes = [{"artifact": n.id, "path": n.path, "producer": n.producer, "reads": ", ".join(n.inputs),
                  "adr": n.adr, "kind": n.kind} for n in lineage.NODES]  # fmt: skip
        return {"reproductions": repro, "benchmark_environment": env,
                "benchmark_source": self.rel(benches[-1]) if benches else None,
                "lineage": nodes, "holdout": self.phases()["holdout"]}  # fmt: skip

    def monitoring(self) -> dict[str, Any]:
        """Phase 6 monitoring replay (ADR-0018). The monitor stage is required; lifecycle and
        gates appear once their stages have run."""
        d = self.phase6
        summary = json.loads(self._need(d / "phase6_monitor.json",
                                        f"metropulse --profile {self.monitoring_profile} phase6 --stage monitor").read_text("utf-8"))  # fmt: skip
        summary.pop("run", None)

        def records(t: pd.DataFrame) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = json.loads(t.to_json(orient="records", date_format="iso"))
            return out  # NaN becomes null

        def csv(name: str, cols: list[str] | None = None) -> list[dict[str, Any]]:
            path = d / name
            if not path.exists():
                return []
            t = pd.read_csv(path)
            return records(t[cols] if cols else t)

        primary = summary["primary_drift_statistic"]
        fam = (
            pd.read_csv(d / "feature_drift_families.csv")
            if (d / "feature_drift_families.csv").exists()
            else pd.DataFrame()
        )
        life = d / "phase6_lifecycle.json"
        lifecycle = json.loads(life.read_text("utf-8")) if life.exists() else {}
        lifecycle.pop("run", None)
        slices = (
            pd.read_csv(d / "slice_flags.csv")
            if (d / "slice_flags.csv").exists()
            else pd.DataFrame()
        )
        return {
            "summary": summary,
            "timeline": csv("alert_timeline.csv"),
            "feature_drift": records(fam[fam["method"] == primary]) if not fam.empty else [],
            "concept_daily": csv("concept_daily.csv", ["day", "log_skill_z", "log_skill_cusum", "log_skill_alarm",
                                                       "bias_z", "bias_cusum", "bias_alarm"]),
            "coverage": csv("coverage_weekly.csv"),
            "completeness": csv("completeness_weekly.csv"),
            "validity": csv("validity_monthly.csv"),
            "slices": records(slices[slices["flag"]]) if not slices.empty else [],
            "anomalies": csv("anomalies_weekly.csv"),
            "schema": csv("schema.csv"),
            "skew": csv("skew.csv"),
            "methods": csv("method_comparison.csv"),
            "gates": csv("gates.csv"),
            "registry_events": csv("registry_events.csv"),
            "lifecycle": lifecycle,
            "sources": [self.rel(d / "phase6_monitor.json"), self.rel(d / "alert_timeline.csv")],
        }  # fmt: skip

    def experiments(self, limit: int = 300) -> list[dict[str, Any]]:
        db = self.data / "mlflow" / "mlflow.db"
        if not db.exists():
            return []
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)  # read-only
        try:
            rows = con.execute(
                """SELECT e.name, r.name, r.status, r.start_time, r.end_time,
                          (SELECT value FROM metrics m WHERE m.run_uuid = r.run_uuid AND m.key = 'mae'
                           ORDER BY m.timestamp DESC LIMIT 1)
                   FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id
                   ORDER BY r.start_time DESC LIMIT ?""", (limit,)).fetchall()  # fmt: skip
        finally:
            con.close()
        return [{"experiment": e, "run": n, "status": s,
                 "started": datetime.fromtimestamp(st / 1000, tz=UTC).isoformat(timespec="seconds") if st else None,
                 "seconds": round((en - st) / 1000, 1) if st and en else None, "mae": mae}
                for e, n, s, st, en, mae in rows]  # fmt: skip

    # ---- simulation ---------------------------------------------------------------------------
    @cached_property
    def fleet_inputs(self) -> Any:
        from metropulse.decision import Inputs
        from metropulse.od import load_network

        if self.settings.optimization is None:
            raise ArtifactMissing(f"profile {self.settings.profile!r} has no optimization section")
        panel = pd.read_parquet(self._need(self.gold / "panel.parquet", "metropulse warehouse"))
        net = load_network(
            self.settings,
            self.zones.rename(columns={"zone_id": "LocationID", "borough": "Borough"}),
        )
        return Inputs(panel, self.settings.optimization, net, self.settings.seed)

    def scenario_bounds(self) -> dict[str, Any]:
        opt = self.settings.optimization
        if opt is None:
            raise ArtifactMissing(f"profile {self.settings.profile!r} has no optimization section")
        hours = pd.read_parquet(
            self._need(self.gold / "panel.parquet", "metropulse warehouse"), columns=["hour"]
        )
        last = hours["hour"].max().normalize() - np.timedelta64(1, "D")
        return {"first_day": opt.eval_start, "last_day": last.date(), "default_day": opt.eval_start,
                "base_fleet_note": "fleet multiplier x vehicles needed for the mean calibration hour"}  # fmt: skip

    def scenario(self, req: ScenarioRequest) -> dict[str, Any]:
        from metropulse.decision import day_metrics
        from metropulse.fleet import Arcs, Params, make_policies, simulate_day

        opt = self.settings.optimization
        if opt is None:
            raise ArtifactMissing("profile has no optimization section")
        inputs = self.fleet_inputs
        day = pd.Timestamp(req.day or opt.eval_start)
        last = inputs.y.index.max().normalize() - np.timedelta64(1, "D")
        if not pd.Timestamp(opt.eval_start) <= day <= last:
            raise ValueError(
                f"day must be between {opt.eval_start} and {last.date()} (after the calibration window)"
            )
        fleet = req.fleet_multiplier * inputs.base_fleet
        p = Params(fleet, req.reposition_cost_per_minute, opt.unmet_penalty, opt.min_service_penalty,
                   opt.max_reposition_minutes)  # fmt: skip
        arcs = Arcs.build(inputs.net, opt.max_reposition_minutes)
        policies = make_policies(arcs, inputs.net.trips_per_vehicle_hour, p, inputs.zone_cap,
                                 req.min_service_ratio, inputs.low_volume)  # fmt: skip
        hours = inputs.day(day, fleet, req.demand_shock, opt.scenarios)
        t0 = time.perf_counter()
        out = []
        for name in req.policies:
            res = simulate_day(policies[name], hours, fleet * inputs.share, inputs.net, arcs, p,
                               req.min_service_ratio, inputs.low_volume, record=True)  # fmt: skip
            m = day_metrics(res, inputs.net, p, inputs.low_volume)
            staged, served = (
                res["staged_by_hour"][req.hour_of_day],
                res["served_by_hour"][req.hour_of_day],
            )
            out.append({"policy": name, "metrics": {k: float(v) for k, v in m.items() if np.isfinite(v)},
                        "staged_vehicles": {i + 1: float(v) for i, v in enumerate(staged) if v > 1e-6},
                        "served_trips": {i + 1: float(v) for i, v in enumerate(served) if v > 1e-6}})  # fmt: skip
        return {"fleet_size": fleet, "demand_trips": float(sum(h.realized.sum() for h in hours)),
                "results": out, "runtime_seconds": time.perf_counter() - t0, "day": day.date()}  # fmt: skip
