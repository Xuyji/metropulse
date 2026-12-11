"""Data lineage (ADR-0019 E6): every artifact, the function that produces it, what it reads, and
the decision record that governs it. `metropulse lineage` writes docs/lineage.md from this
registry; a test checks the producers exist, every input is registered, and the doc is current.
Paths use `<p>` for the profile."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Node:
    id: str
    path: str
    producer: str  # "module:function", or "external" for a raw source
    inputs: tuple[str, ...] = ()
    adr: str = ""
    kind: str = "artifact"  # raw | artifact | report


RAW = [
    Node(
        "tlc_trips",
        "data/bronze/fhvhv_tripdata_YYYY-MM.parquet",
        "external",
        kind="raw",
        adr="0007",
    ),
    Node("zone_lookup", "data/bronze/taxi_zone_lookup.csv", "external", kind="raw"),
    Node("zone_shapes", "data/bronze/taxi_zones.zip", "external", kind="raw"),
    Node("external_sources", "data/bronze/external/raw/*", "external", kind="raw", adr="0014"),
    Node("cbd_zones", "raw/policy/cbd_taxi_zones.csv", "external", kind="raw", adr="0015"),
    Node("cbd_speeds", "raw/policy/cbd_speeds.json", "external", kind="raw", adr="0015"),
]

NODES = [
    *RAW,
    Node("bronze_manifest", "data/bronze/_manifest.json", "metropulse.ingest:ingest", ("tlc_trips", "zone_lookup"), "0011"),
    Node("warehouse_parts", "data/gold/<p>/parts/YYYY-MM/", "metropulse.warehouse:build_parts", ("tlc_trips",), "0019"),
    Node("panel", "data/gold/<p>/panel.parquet", "metropulse.warehouse:build", ("tlc_trips", "warehouse_parts", "zone_lookup"), "0007"),
    Node("wait_sample", "data/gold/<p>/wait_sample.parquet", "metropulse.warehouse:build", ("tlc_trips", "warehouse_parts"), "0007"),
    Node("zones", "data/gold/<p>/zones.parquet", "metropulse.warehouse:build", ("zone_lookup",), "0007"),
    Node("warehouse_run", "reports/generated/actual/<p>/warehouse_run.json", "metropulse.warehouse:build", ("tlc_trips",), "0019", "report"),
    Node("od", "data/gold/<p>/od/", "metropulse.od:build_od", ("tlc_trips",), "0009"),
    Node("study_research", "reports/generated/actual/<p>/research/", "metropulse.study:run_study", ("panel", "zones"), "0008", "report"),
    Node("reliability", "reports/generated/actual/<p>/reliability/", "metropulse.reliability:run", ("panel", "wait_sample", "zones"), "0005", "report"),
    Node("fleet", "reports/generated/synthetic/<p>/fleet/", "metropulse.decision:run_fleet_study", ("panel", "zones", "od"), "0009", "report"),
    Node("serving", "data/serving/<p>/", "metropulse.serving:build_serving", ("panel", "zones", "zone_shapes", "study_research", "reliability", "fleet"), "0010"),
    Node("external_tables", "data/bronze/external/*.parquet", "metropulse.external:fetch_all", ("external_sources",), "0014"),
    Node("dev_features", "data/gold/<p>/phase1/dev_features.parquet", "metropulse.phase1:dev_frame", ("panel", "zones", "zone_shapes", "tlc_trips"), "0013"),
    Node("phase1_selection", "reports/generated/actual/<p>/phase1/select_*", "metropulse.phase1:run_select", ("dev_features",), "0013", "report"),
    Node("phase1_drift", "reports/generated/actual/<p>/phase1/drift_*", "metropulse.phase1:run_drift", ("dev_features", "phase1_selection"), "0013", "report"),
    Node("phase2_ablation", "reports/generated/actual/<p>/phase2/", "metropulse.phase2:run_ablation", ("dev_features", "external_tables"), "0014", "report"),
    Node("policy_flows", "data/gold/<p>/phase3/", "metropulse.policy:aggregate", ("tlc_trips", "cbd_zones"), "0015"),
    Node("policy_results", "reports/generated/actual/<p>/phase3/", "metropulse.policy_analysis:run", ("policy_flows", "cbd_speeds"), "0015", "report"),
    Node("phase4_predictions", "data/gold/<p>/phase4/point_*, quantiles_*", "metropulse.phase4:run_predict", ("dev_features",), "0016"),
    Node("phase4_evaluation", "reports/generated/actual/<p>/phase4/", "metropulse.phase4:run_evaluate", ("phase4_predictions", "panel", "external_tables"), "0016", "report"),
    Node("phase4_anomaly", "reports/generated/actual/<p>/phase4/anomaly_*", "metropulse.phase4_analysis:run_anomaly", ("phase4_predictions", "phase4_evaluation", "external_tables"), "0016", "report"),
    Node("phase4_tradeoff", "reports/generated/actual/<p>/phase4/tradeoff_*", "metropulse.phase4_analysis:run_tradeoff", ("phase4_evaluation", "phase1_selection"), "0016", "report"),
    Node("phase5_simulations", "data/gold/<p>/phase5/", "metropulse.phase5:run_simulations", ("panel", "zones", "od", "phase4_predictions"), "0017"),
    Node("phase5_results", "reports/generated/synthetic/<p>/phase5/", "metropulse.phase5_analysis:run_analysis", ("phase5_simulations",), "0017", "report"),
    Node("phase6_monitor", "reports/generated/actual/<p>/phase6/", "metropulse.phase6:run_monitor", ("phase4_predictions", "dev_features", "panel", "warehouse_run", "tlc_trips", "phase4_evaluation"), "0018", "report"),
    Node("phase6_lifecycle", "reports/generated/actual/<p>/phase6/phase6_lifecycle.json", "metropulse.lifecycle:run_lifecycle", ("phase6_monitor", "dev_features", "phase4_predictions", "phase1_selection"), "0018", "report"),
    Node("pit_validation", "reports/generated/actual/<p>/pit_validation.csv", "metropulse.pit:validate", ("panel", "zones", "zone_shapes", "tlc_trips"), "0019", "report"),
]  # fmt: skip


def check() -> list[str]:
    """Problems: unknown producers, unregistered inputs, duplicate ids."""
    ids = [n.id for n in NODES]
    problems = [f"duplicate id {i}" for i in set(ids) if ids.count(i) > 1]
    for n in NODES:
        if n.producer != "external":
            mod, fn = n.producer.split(":")
            if not hasattr(importlib.import_module(mod), fn):
                problems.append(f"{n.id}: producer {n.producer} does not exist")
        problems += [f"{n.id}: input {i} is not registered" for i in n.inputs if i not in ids]
    return problems


def markdown() -> str:
    lines = ["# Data lineage", "",
             "Generated from `src/metropulse/lineage.py` by `metropulse lineage` (ADR-0019). Do not edit by hand.",
             "`<p>` is the profile. Raw sources are external downloads; everything else is rebuilt by the",
             "named function.", "", "```mermaid", "flowchart LR"]  # fmt: skip
    for n in NODES:
        shape = (
            ("[(", ")]")
            if n.kind == "raw"
            else (("[/", "/]") if n.kind == "report" else ("[", "]"))
        )
        lines.append(f"  {n.id}{shape[0]}{n.id}{shape[1]}")
    lines += [f"  {i} --> {n.id}" for n in NODES for i in n.inputs]
    lines += ["```", "", "| Artifact | Path | Produced by | Reads | ADR |", "|---|---|---|---|---|"]
    for n in NODES:
        lines.append(
            f"| {n.id} | `{n.path}` | `{n.producer}` | {', '.join(n.inputs) or '-'} | {n.adr or '-'} |"
        )
    return "\n".join(lines) + "\n"


def write(path: Path) -> Path:
    if problems := check():
        raise ValueError("lineage registry is inconsistent: " + "; ".join(problems))
    path.write_text(markdown(), encoding="utf-8")
    return path
