"""Command-line entry point: `metropulse [--profile NAME] <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from metropulse.config import PROFILES, load_settings
from metropulse.sources import planned_urls

# Same order as metropulse.study.ALL_STAGES (kept literal: importing study loads LightGBM; a test
# keeps the two in step).
RESEARCH_STAGES = ["eda", "tune", "cv", "ablation", "final", "compare", "persistence", "report"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="metropulse")
    parser.add_argument("--profile", choices=PROFILES, help="default: $METROPULSE_PROFILE or small")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print the resolved configuration as JSON")
    sub.add_parser("sources", help="list the TLC files this profile needs")
    sub.add_parser("ingest", help="download + verify bronze files, write the source manifest")
    sub.add_parser("lineage", help="write docs/lineage.md from the lineage registry (ADR-0019)")
    sub.add_parser("provenance", help="write docs/provenance.md from every result's run metadata")
    sub.add_parser("pit", help="point-in-time feature validation on the real panel (ADR-0019 E7)")
    wh = sub.add_parser(
        "warehouse", help="build silver/gold tables and data-quality counts in DuckDB"
    )
    wh.add_argument(
        "--incremental",
        action="store_true",
        help="reuse unchanged per-month parts (ADR-0019); same outputs as a full build",
    )
    rl = sub.add_parser(
        "reliability", help="train, calibrate and evaluate forecasts; write reports"
    )
    rl.add_argument(
        "--track", action="store_true", help="log the run to MLflow (needs --extra tracking)"
    )
    rs = sub.add_parser("research", help="forecasting study (profile needs a `research:` section)")
    rs.add_argument(
        "--stage",
        action="append",
        choices=RESEARCH_STAGES,
        help="repeatable; default: every stage except `compare` (rebuild tables from cache)",
    )
    rs.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    fl = sub.add_parser(
        "fleet", help="SIMULATED fleet allocation study (profile needs `optimization:`)"
    )
    fl.add_argument("--no-sensitivity", action="store_true", help="base case only")
    fl.add_argument(
        "--windows", action="store_true", help="multi-window study (optimization.windows)"
    )
    fl.add_argument(
        "--track", action="store_true", help="log the run to MLflow (needs --extra tracking)"
    )
    sub.add_parser("serving", help="build compact app artifacts (data/serving/<profile>/)")
    p1 = sub.add_parser(
        "phase1", help="Phase 1 advanced forecasting (ADR-0013); run stages in order"
    )
    p1.add_argument(
        "--stage",
        required=True,
        choices=["features", "hpo", "select", "sensitivity", "drift", "holdout", "report"],
    )
    p1.add_argument("--family", choices=["lightgbm", "xgboost", "catboost"], help="for --stage hpo")
    p4 = sub.add_parser(
        "phase4", help="Phase 4 uncertainty evaluation (ADR-0016); run stages in order"
    )
    p4.add_argument(
        "--stage",
        required=True,
        choices=["predict", "evaluate", "bands", "anomaly", "tradeoff", "report"],
    )
    p6 = sub.add_parser(
        "phase6", help="Phase 6 monitoring replay, lifecycle and quality gates (ADR-0018)"
    )
    p6.add_argument("--stage", required=True, choices=["monitor", "lifecycle", "gates", "report"])
    p5 = sub.add_parser(
        "phase5", help="Phase 5 SIMULATED forecast-driven fleet allocation (ADR-0017)"
    )
    p5.add_argument("--stage", required=True, choices=["od", "simulate", "analyse"])
    p5.add_argument("--jobs", type=int, default=1, help="parallel (experiment, window) tasks")
    p9 = sub.add_parser("phase9", help="Phase 9 out-of-time validation on 2026 (ADR-0021)")
    p9.add_argument(
        "--stage", required=True, choices=["freeze", "policy", "monitor", "analyse", "q4", "report"]
    )
    p9.add_argument("--incident", help="reason for rerunning a stage that already read 2026")
    p3 = sub.add_parser(
        "policy", help="Phase 3 congestion pricing study (ADR-0015); run stages in order"
    )
    p3.add_argument("--stage", required=True, choices=["aggregate", "analyse", "report"])
    p3.add_argument("--extension", action="store_true", help="the 2026 extension (amendment 13)")
    p2 = sub.add_parser("phase2", help="Phase 2 external data (ADR-0014); run stages in order")
    p2.add_argument("--stage", required=True, choices=["fetch", "ablate", "report"])
    p1.add_argument(
        "--trials", type=int, help="override the pre-registered trial count (tests only)"
    )
    sub.add_parser(
        "site", help="build the static public dashboard (site/index.html) from committed results"
    )
    ex = sub.add_parser(
        "experiments", help="development-period experiments (2024 only; 2025 untouched)"
    )
    ex.add_argument("--kind", action="append", choices=["point", "intervals"], help="default: both")
    rp = sub.add_parser(
        "reproduce",
        help="re-run tune, cv and final in a scratch dir and compare with the stored results",
    )
    rp.add_argument(
        "--from", dest="from_dir", help="only compare: re-use an earlier run's scratch dir"
    )
    args = parser.parse_args(argv)

    settings = load_settings(args.profile)
    if args.command == "config":
        print(settings.model_dump_json(indent=2))
    elif args.command == "sources":
        print("\n".join(planned_urls(settings)))
    elif args.command == "ingest":
        from metropulse.ingest import ingest

        files = ingest(settings)["files"]
        print(json.dumps({k: v.get("rows") for k, v in files.items()}, indent=2))
    elif args.command == "lineage":
        from metropulse import lineage

        print(lineage.write(Path(__file__).parents[2] / "docs" / "lineage.md"))
    elif args.command == "provenance":
        from metropulse import provenance

        print(provenance.write())
    elif args.command == "pit":
        import pandas as pd

        from metropulse import pit
        from metropulse.experiments import neighbor_matrix, zone_centroids
        from metropulse.graph import flow_matrix
        from metropulse.research import _research, load_frames
        from metropulse.serving import zones_geojson

        r = _research(settings)
        panel, zones = load_frames(settings)
        panel = panel[panel["hour"] < pd.Timestamp(r.dev_end) + pd.Timedelta(days=1)]  # no holdout
        start = pd.Timestamp(settings.data.first_day) + pd.Timedelta(weeks=8)
        cuts = [
            m + pd.Timedelta(days=14, hours=10) for m in pd.date_range(start, r.dev_end, freq="3MS")
        ]
        geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
        knn = neighbor_matrix(zone_centroids(geo), list(range(1, 264)))
        up = flow_matrix(settings.paths.data_dir / "bronze")
        report = pit.validate(panel, cuts, {"base": pit.base_builder(zones, r.horizons),
                                            "knn": pit.graph_builder(knn, "knn"), "up": pit.graph_builder(up, "up")})  # fmt: skip
        out = settings.paths.reports_dir / "generated" / "actual" / settings.profile
        out.mkdir(parents=True, exist_ok=True)
        report.to_csv(out / "pit_validation.csv", index=False)
        bad = int(report["mismatches"].sum())
        print(json.dumps({"cuts": len(cuts), "features": int(report["feature"].nunique()),
                          "origins_compared": int(report["origins"].sum()), "mismatches": bad}))  # fmt: skip
        return 1 if bad else 0
    elif args.command == "warehouse":
        from metropulse.warehouse import build

        record = build(settings, incremental=args.incremental)
        print(json.dumps({k: v for k, v in record.items() if k != "monthly"}, indent=2))
    elif args.command == "research":
        from metropulse.study import ALL_STAGES, STAGES, run_study

        stages = tuple(s for s in ALL_STAGES if s in args.stage) if args.stage else STAGES
        print(json.dumps(run_study(settings, stages, track=not args.no_track)["stage_seconds"]))
    elif args.command == "serving":
        from metropulse.serving import build_serving

        print(json.dumps(build_serving(settings)))
    elif args.command == "site":
        from metropulse.site import build as build_site

        path = build_site(settings, Path(__file__).resolve().parents[2] / "site")
        print(path, f"{path.stat().st_size / 1e6:.2f} MB")
    elif args.command == "phase1":
        from metropulse import phase1
        from metropulse.serving import zones_geojson

        geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
        if args.stage == "report":
            print(phase1.write_report(settings))
            return 0
        if args.stage == "holdout":
            print(json.dumps(phase1.run_holdout(settings, geo), default=str))
            return 0
        if args.stage == "sensitivity":
            print(phase1.run_block_sensitivity(settings).to_string(index=False))
            return 0
        frame = phase1.dev_frame(settings, geo)
        if args.stage == "hpo":
            if not args.family:
                parser.error("--stage hpo needs --family")
            print(
                json.dumps(phase1.run_hpo(settings, frame, args.family, args.trials), default=str)
            )
        elif args.stage == "select":
            print(json.dumps(phase1.run_select(settings, frame, geo)["winner"]))
        elif args.stage == "drift":
            winner = json.loads(
                (phase1.out_dir(settings) / "select_summary.json").read_text("utf-8")
            )["winner"]
            print(json.dumps(phase1.run_drift(settings, frame, winner)["adopted_cadence"]))
        else:
            print(len(frame), "feature rows cached")
    elif args.command == "phase4":
        from metropulse import phase4
        from metropulse.serving import zones_geojson

        if args.stage == "predict":
            geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
            print(json.dumps(phase4.run_predict(settings, geo)))
        elif args.stage == "evaluate":
            print(json.dumps(phase4.run_evaluate(settings)["winner"]))
        elif args.stage == "bands":
            print(phase4.run_bands(settings)["cov_80"].describe().to_json())
        else:
            from metropulse import phase4_analysis as p4a

            if args.stage == "anomaly":
                print(json.dumps(p4a.run_anomaly(settings)["ordinary_flag_rate"]))
            elif args.stage == "tradeoff":
                print(json.dumps(p4a.run_tradeoff(settings)))
            else:
                print(p4a.write_report(settings))
    elif args.command == "phase6":
        if args.stage == "monitor":
            from metropulse import phase6

            print(
                json.dumps(
                    {
                        "primary_drift_statistic": phase6.run_monitor(settings)[
                            "primary_drift_statistic"
                        ]
                    }
                )
            )
        else:
            from metropulse import lifecycle

            if args.stage == "lifecycle":
                from metropulse.serving import zones_geojson

                geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
                print(json.dumps(lifecycle.run_lifecycle(settings, geo)["refits"]))
            elif args.stage == "gates":
                ok, table = lifecycle.run_gates(settings)
                print(table.to_string(index=False))
                return 0 if ok else 1  # non-zero on any failed gate, so CI can block on it
            else:
                print(lifecycle.write_report(settings))
    elif args.command == "phase9":
        from metropulse import phase9

        if args.stage == "freeze":
            from metropulse.serving import zones_geojson

            geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
            print(json.dumps(phase9.freeze(settings, geo), default=str))
        elif args.stage == "report":
            print(phase9.write_report(settings))
        else:
            stage = {"policy": phase9.policy_replay, "monitor": phase9.monitor_replay,
                     "analyse": phase9.analyse, "q4": phase9.correct_q4}[args.stage]  # fmt: skip
            print(json.dumps(stage(settings, args.incident), default=str))
    elif args.command == "phase5":
        if args.stage == "od":
            from metropulse.od import build_od

            print(json.dumps(build_od(settings)))
        elif args.stage == "simulate":
            from metropulse import phase5

            print(json.dumps(phase5.run_simulations(settings, args.jobs)))
        else:
            from metropulse import phase5_analysis

            print(json.dumps(phase5_analysis.run_analysis(settings)["decision"], default=str))
    elif args.command == "policy":
        from metropulse.policy import EXTENSION, MAIN
        from metropulse.research import load_frames

        study = EXTENSION if args.extension else MAIN

        _, zones = load_frames(settings)
        if args.stage == "aggregate":
            from metropulse.policy import aggregate

            print(json.dumps(aggregate(settings, zones, study)))
        elif args.stage == "analyse":
            from metropulse.policy_analysis import run as run_policy

            print(json.dumps(run_policy(settings, zones, study)["language"], default=str))
        else:
            from metropulse.policy_report import write_report as write_policy_report

            print(write_policy_report(settings, study))
    elif args.command == "phase2":
        from metropulse import phase2
        from metropulse.serving import zones_geojson

        geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
        if args.stage == "fetch":
            from metropulse.external import fetch_all

            print(json.dumps(fetch_all(settings, geo)["tables"], default=str, indent=1))
        elif args.stage == "ablate":
            print(json.dumps(phase2.run_ablation(settings, geo)["adopted"]))
        else:
            print(phase2.write_report(settings))
    elif args.command == "experiments":
        from metropulse.experiments import run_experiments
        from metropulse.serving import zones_geojson

        geo = zones_geojson(settings.paths.data_dir / "bronze" / "taxi_zones.zip")
        kinds = tuple(args.kind or ("point", "intervals"))
        print(json.dumps(run_experiments(settings, geo, kinds), default=str))
    elif args.command == "reproduce":
        from metropulse.reproduce import reproduce

        res = reproduce(
            settings,
            Path(args.from_dir) if args.from_dir else None,
            compare_only=bool(args.from_dir),
        )
        print(json.dumps({k: res[k] for k in ("run_commit", "compared_at_commit", "best_params_identical",
                                              "tables_compared", "tables_identical")}))  # fmt: skip
    elif args.command == "fleet":
        from metropulse.decision import run_fleet_study
        from metropulse.od import build_od

        print(json.dumps(build_od(settings)))
        if args.windows:
            from metropulse.decision import run_fleet_windows

            wm = run_fleet_windows(settings)
            print(json.dumps([w["window"] for w in wm["windows"]]), wm["runtime_seconds"], "s")
            return 0
        meta = run_fleet_study(settings, include_sensitivity=not args.no_sensitivity)
        print(json.dumps(meta["derived"], default=str), meta["runtime_seconds"], "s")
        if args.track:
            from metropulse.tracking import track_fleet

            track_fleet(settings, meta)
    else:
        from metropulse.reliability import run

        summary = run(settings)
        print(json.dumps(summary["demand"]["rows"]), summary["runtime_seconds"], "s")
        if args.track:
            from metropulse.tracking import track_reliability

            track_reliability(settings, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
