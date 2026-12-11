# Data lineage

Generated from `src/metropulse/lineage.py` by `metropulse lineage` (ADR-0019). Do not edit by hand.
`<p>` is the profile. Raw sources are external downloads; everything else is rebuilt by the
named function.

```mermaid
flowchart LR
  tlc_trips[(tlc_trips)]
  zone_lookup[(zone_lookup)]
  zone_shapes[(zone_shapes)]
  external_sources[(external_sources)]
  cbd_zones[(cbd_zones)]
  cbd_speeds[(cbd_speeds)]
  bronze_manifest[bronze_manifest]
  warehouse_parts[warehouse_parts]
  panel[panel]
  wait_sample[wait_sample]
  zones[zones]
  warehouse_run[/warehouse_run/]
  od[od]
  study_research[/study_research/]
  reliability[/reliability/]
  fleet[/fleet/]
  serving[serving]
  external_tables[external_tables]
  dev_features[dev_features]
  phase1_selection[/phase1_selection/]
  phase1_drift[/phase1_drift/]
  phase2_ablation[/phase2_ablation/]
  policy_flows[policy_flows]
  policy_results[/policy_results/]
  phase4_predictions[phase4_predictions]
  phase4_evaluation[/phase4_evaluation/]
  phase4_anomaly[/phase4_anomaly/]
  phase4_tradeoff[/phase4_tradeoff/]
  phase5_simulations[phase5_simulations]
  phase5_results[/phase5_results/]
  phase6_monitor[/phase6_monitor/]
  phase6_lifecycle[/phase6_lifecycle/]
  pit_validation[/pit_validation/]
  tlc_trips --> bronze_manifest
  zone_lookup --> bronze_manifest
  tlc_trips --> warehouse_parts
  tlc_trips --> panel
  warehouse_parts --> panel
  zone_lookup --> panel
  tlc_trips --> wait_sample
  warehouse_parts --> wait_sample
  zone_lookup --> zones
  tlc_trips --> warehouse_run
  tlc_trips --> od
  panel --> study_research
  zones --> study_research
  panel --> reliability
  wait_sample --> reliability
  zones --> reliability
  panel --> fleet
  zones --> fleet
  od --> fleet
  panel --> serving
  zones --> serving
  zone_shapes --> serving
  study_research --> serving
  reliability --> serving
  fleet --> serving
  external_sources --> external_tables
  panel --> dev_features
  zones --> dev_features
  zone_shapes --> dev_features
  tlc_trips --> dev_features
  dev_features --> phase1_selection
  dev_features --> phase1_drift
  phase1_selection --> phase1_drift
  dev_features --> phase2_ablation
  external_tables --> phase2_ablation
  tlc_trips --> policy_flows
  cbd_zones --> policy_flows
  policy_flows --> policy_results
  cbd_speeds --> policy_results
  dev_features --> phase4_predictions
  phase4_predictions --> phase4_evaluation
  panel --> phase4_evaluation
  external_tables --> phase4_evaluation
  phase4_predictions --> phase4_anomaly
  phase4_evaluation --> phase4_anomaly
  external_tables --> phase4_anomaly
  phase4_evaluation --> phase4_tradeoff
  phase1_selection --> phase4_tradeoff
  panel --> phase5_simulations
  zones --> phase5_simulations
  od --> phase5_simulations
  phase4_predictions --> phase5_simulations
  phase5_simulations --> phase5_results
  phase4_predictions --> phase6_monitor
  dev_features --> phase6_monitor
  panel --> phase6_monitor
  warehouse_run --> phase6_monitor
  tlc_trips --> phase6_monitor
  phase4_evaluation --> phase6_monitor
  phase6_monitor --> phase6_lifecycle
  dev_features --> phase6_lifecycle
  phase4_predictions --> phase6_lifecycle
  phase1_selection --> phase6_lifecycle
  panel --> pit_validation
  zones --> pit_validation
  zone_shapes --> pit_validation
  tlc_trips --> pit_validation
```

| Artifact | Path | Produced by | Reads | ADR |
|---|---|---|---|---|
| tlc_trips | `data/bronze/fhvhv_tripdata_YYYY-MM.parquet` | `external` | - | 0007 |
| zone_lookup | `data/bronze/taxi_zone_lookup.csv` | `external` | - | - |
| zone_shapes | `data/bronze/taxi_zones.zip` | `external` | - | - |
| external_sources | `data/bronze/external/raw/*` | `external` | - | 0014 |
| cbd_zones | `raw/policy/cbd_taxi_zones.csv` | `external` | - | 0015 |
| cbd_speeds | `raw/policy/cbd_speeds.json` | `external` | - | 0015 |
| bronze_manifest | `data/bronze/_manifest.json` | `metropulse.ingest:ingest` | tlc_trips, zone_lookup | 0011 |
| warehouse_parts | `data/gold/<p>/parts/YYYY-MM/` | `metropulse.warehouse:build_parts` | tlc_trips | 0019 |
| panel | `data/gold/<p>/panel.parquet` | `metropulse.warehouse:build` | tlc_trips, warehouse_parts, zone_lookup | 0007 |
| wait_sample | `data/gold/<p>/wait_sample.parquet` | `metropulse.warehouse:build` | tlc_trips, warehouse_parts | 0007 |
| zones | `data/gold/<p>/zones.parquet` | `metropulse.warehouse:build` | zone_lookup | 0007 |
| warehouse_run | `reports/generated/actual/<p>/warehouse_run.json` | `metropulse.warehouse:build` | tlc_trips | 0019 |
| od | `data/gold/<p>/od/` | `metropulse.od:build_od` | tlc_trips | 0009 |
| study_research | `reports/generated/actual/<p>/research/` | `metropulse.study:run_study` | panel, zones | 0008 |
| reliability | `reports/generated/actual/<p>/reliability/` | `metropulse.reliability:run` | panel, wait_sample, zones | 0005 |
| fleet | `reports/generated/synthetic/<p>/fleet/` | `metropulse.decision:run_fleet_study` | panel, zones, od | 0009 |
| serving | `data/serving/<p>/` | `metropulse.serving:build_serving` | panel, zones, zone_shapes, study_research, reliability, fleet | 0010 |
| external_tables | `data/bronze/external/*.parquet` | `metropulse.external:fetch_all` | external_sources | 0014 |
| dev_features | `data/gold/<p>/phase1/dev_features.parquet` | `metropulse.phase1:dev_frame` | panel, zones, zone_shapes, tlc_trips | 0013 |
| phase1_selection | `reports/generated/actual/<p>/phase1/select_*` | `metropulse.phase1:run_select` | dev_features | 0013 |
| phase1_drift | `reports/generated/actual/<p>/phase1/drift_*` | `metropulse.phase1:run_drift` | dev_features, phase1_selection | 0013 |
| phase2_ablation | `reports/generated/actual/<p>/phase2/` | `metropulse.phase2:run_ablation` | dev_features, external_tables | 0014 |
| policy_flows | `data/gold/<p>/phase3/` | `metropulse.policy:aggregate` | tlc_trips, cbd_zones | 0015 |
| policy_results | `reports/generated/actual/<p>/phase3/` | `metropulse.policy_analysis:run` | policy_flows, cbd_speeds | 0015 |
| phase4_predictions | `data/gold/<p>/phase4/point_*, quantiles_*` | `metropulse.phase4:run_predict` | dev_features | 0016 |
| phase4_evaluation | `reports/generated/actual/<p>/phase4/` | `metropulse.phase4:run_evaluate` | phase4_predictions, panel, external_tables | 0016 |
| phase4_anomaly | `reports/generated/actual/<p>/phase4/anomaly_*` | `metropulse.phase4_analysis:run_anomaly` | phase4_predictions, phase4_evaluation, external_tables | 0016 |
| phase4_tradeoff | `reports/generated/actual/<p>/phase4/tradeoff_*` | `metropulse.phase4_analysis:run_tradeoff` | phase4_evaluation, phase1_selection | 0016 |
| phase5_simulations | `data/gold/<p>/phase5/` | `metropulse.phase5:run_simulations` | panel, zones, od, phase4_predictions | 0017 |
| phase5_results | `reports/generated/synthetic/<p>/phase5/` | `metropulse.phase5_analysis:run_analysis` | phase5_simulations | 0017 |
| phase6_monitor | `reports/generated/actual/<p>/phase6/` | `metropulse.phase6:run_monitor` | phase4_predictions, dev_features, panel, warehouse_run, tlc_trips, phase4_evaluation | 0018 |
| phase6_lifecycle | `reports/generated/actual/<p>/phase6/phase6_lifecycle.json` | `metropulse.lifecycle:run_lifecycle` | phase6_monitor, dev_features, phase4_predictions, phase1_selection | 0018 |
| pit_validation | `reports/generated/actual/<p>/pit_validation.csv` | `metropulse.pit:validate` | panel, zones, zone_shapes, tlc_trips | 0019 |
