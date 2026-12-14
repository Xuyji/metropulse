# Dataset card: NYC high-volume for-hire vehicle trips

What MetroPulse is built on, how it was processed, and what it cannot tell you. Counts come from
`reports/generated/actual/study/warehouse_run.json`; data limits in more depth are in
[data_limitations.md](data_limitations.md).

## Source

| | |
|---|---|
| Publisher | NYC Taxi & Limousine Commission (TLC), Trip Record Data |
| Dataset | High Volume For-Hire Vehicle (HVFHV) trip records: Uber (HV0003) and Lyft (HV0005); in 2023–2025 every record is one of the two |
| Access | Public monthly Parquet files (`fhvhv_tripdata_YYYY-MM.parquet`) from TLC's CloudFront distribution; terms of use are TLC's and NYC Open Data's |
| Months used | 2023-01 to 2025-12 for development; 2026-01 to 2026-10 downloaded and reserved as the unseen evaluation period (ADR-0013, ADR-0021) |
| Integrity | Every file's size and SHA-256 are recorded in `data/bronze/_manifest.json`; results record that manifest's hash (docs/provenance.md) |
| Zones | 263 TLC taxi zones (`taxi_zone_lookup.csv`, `taxi_zones.zip`); 264/265 mean unknown or outside NYC |

## Scale (development period, 2023–2025)

| Year | Trip records | Accepted |
|---|---|---|
| 2023 | 232,490,020 | 232,479,150 |
| 2024 | 239,470,448 | 239,460,997 |
| 2025 | 243,589,684 | 243,579,286 |
| **Total** | **715,550,152** | **715,519,433** |

- **Rejected:** 30,719 records (pickup zone 264/265, a missing pickup time, or a pickup outside
  the file's month). Counted per reason, never imputed.
- **Modelling table:** a zone × hour panel of 263 zones × 26,304 hours = 6,917,952 rows; 789
  rows fall on the spring-forward DST gap and 789 on the fall-back overlap and are flagged.
  Trips in the overlap hours (which occur twice in local time) are left out of the panel, so
  the panel sums to 715,323,195 trips: 196,238 fewer than were accepted.
- **Wait-time sample:** 7,082,869 trips, drawn by a deterministic hash.

## Fields used

| Field | Use |
|---|---|
| `pickup_datetime`, `PULocationID` | demand: trips per pickup zone and hour (the forecast target) |
| `request_datetime` | pickup wait (pickup − request), kept when between 0 and 1 hour |
| `DOLocationID`, `trip_time`, `trip_miles` | origin–destination flows and travel times for the simulator; Phase 3 secondary outcomes |
| `cbd_congestion_fee` (from 2025) | share of trips paying the congestion charge (Phase 3, descriptive) |
| `hvfhs_license_num` | company share; wait-time analyses |

Fares, tips and driver pay are not used. The data has no rider or driver identifiers.

## Definitions

- **A trip** is an accepted record counted in the hour and zone of its pickup. The panel is
  "accepted trips", not "completed trips": TLC does not record unfulfilled requests.
- **Missing hours:** an hour with no trips anywhere in the city is a feed outage and is marked
  missing, not zero; a zone with no trips in an hour when the rest of the city has trips is zero.
- **Forecast origin:** a forecast for hour `t` at horizon `h` may use data up to the end of hour
  `t − h`. Phase 7's point-in-time check rebuilds features from truncated panels and finds no
  difference.

## External data (Phase 2, ADR-0014)

Each row carries `available_at`, the earliest time it could have been known; a feature enters a
forecast only if it was available at the origin.

| Group | Source |
|---|---|
| Observed weather | NOAA GHCN-hourly: Central Park, LaGuardia, JFK |
| Weather forecasts | Open-Meteo archived day-2 runs |
| Calendar | US federal holidays and observances (computed) |
| Sports | ESPN public schedules (8 NY teams, 6 venues) |
| Transit | MTA subway and Bridges & Tunnels service alerts (data.ny.gov) |
| Congestion pricing | MTA Central Business District entries (data.ny.gov) |
| Airports | BTS on-time flight records for JFK and LGA |
| Permitted events | NYC street-event permits (data.cityofnewyork.us) |

None of these groups improved accuracy under the pre-registered rule, so the adopted model uses
none of them (Phase 2 report).

## Known structural breaks

- **Congestion pricing** started 2025-01-05 in Manhattan below 60th Street (Phase 3).
- **DST transitions** each March and November (flagged hours).
- **A new fee column** (`cbd_congestion_fee`) appears in 2025 files; the schema contract allows it.

## Coverage and bias

- **Volume is concentrated.** Manhattan and the airports dominate pickups, so citywide error
  metrics weigh busy zones most. Error is also reported by volume segment and borough.
- **Low-volume zones** (under 1 trip per hour) are mostly zeros; their error is reported
  separately and is largely Poisson noise.
- **Only completed, recorded trips:** demand that went unserved, and street-hail taxis, are not
  in this dataset.
- **Phase 3 sample:** control zones need 20 daily trips before the policy; this drops 4 of 191
  control zones (0.005% of control trips) and no treated zone.

## Splits

| Period | Use |
|---|---|
| 2023 | training history only |
| 2024 | hyperparameter search, follow-up experiments, monitoring calibration |
| 2025 | model and method selection (Phases 1, 2, 4, 5), policy analysis |
| 2026-01 to 2026-10 | scored once, after every choice was frozen (Phase 9) |
