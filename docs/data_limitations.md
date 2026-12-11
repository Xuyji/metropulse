# What the public HVFHV data can and cannot measure

Source: NYC TLC High Volume For-Hire Vehicle trip records (monthly Parquet, data dictionary on
the TLC site). One row = one **completed** trip by a high-volume base (license numbers map to
companies: in 2023-2025 only `HV0003` (Uber, 73% of trips) and `HV0005` (Lyft, 27%) appear). The schema is checked on
every file by `metropulse.contracts.check_trip_file`; observed changes are listed in
docs/data_quality.md.

## Measurable (with caveats)

| Quantity | How | Caveat |
|---|---|---|
| Completed trips per zone per hour | count by `PULocationID`, `pickup_datetime` | Completed only; see censoring below |
| Pickup wait time | `pickup_datetime − request_datetime` | Only for trips that were completed; `on_scene_datetime` is incomplete for some bases |
| Trip duration and distance | `trip_time`, `trip_miles` | Self-reported by bases; outliers need contracts |
| Rider fare components, driver pay | `base_passenger_fare`, fees, `tips`, `driver_pay` | Not the price shown to riders who declined |
| Shared / WAV / Access-a-Ride flags | flag columns | Request vs match flags differ in meaning |

## Not measurable

- **True demand.** Requests that were never fulfilled (no driver, rider cancelled, price too high)
  are absent. All "demand" forecasts are forecasts of **completed-trip volume**, a censored lower
  bound on demand. Censoring is likely worst exactly when supply is scarce.
- **Supply.** No vehicle positions, idle time, online drivers, or fleet size. Allocation models
  therefore use *assumed* supply and are **synthetic** by construction.
- **Wait times of riders who gave up.** The wait-time distribution is conditional on completion
  and is biased low where riders abandon long waits.
- **Prices offered / surge multipliers / ETAs shown in the app.** Not in the data.
- **Causal effects of any intervention.** Optimization outputs are what-if scenarios under stated
  assumptions, not estimates of what would happen if an operator acted on them.
- **Location finer than taxi zone (263 zones + unknowns).** No coordinates.
- **Rider or driver identity / repeat behavior.** No IDs.

## Coverage: whose trips, where

Counts below are from the `study` warehouse (2023-01..2025-12, 715,550,152 trip records, generated
`reports/generated/actual/study/warehouse_run.json`; borough sums from `data/gold/study/panel.parquet`).

- **Two companies only.** High-volume for-hire trips (Uber, Lyft). Yellow and green taxis, smaller
  for-hire bases, transit, bikes and walking are absent. "Demand" here is ride-hail demand that
  these two platforms served, not mobility demand in a zone.
- **Uneven by borough.** Manhattan 38.8% of trips, Brooklyn 26.3%, Queens 21.0%, Bronx 12.4%,
  Staten Island 1.5%. Metrics pooled over zones (WAPE, the bootstrap ratios) are dominated by
  high-volume zones; per-borough and per-volume-segment tables exist for that reason, and the
  low-volume segments have far higher relative error.
- **Airports.** JFK and LaGuardia average ~490 and ~530 pickups/hour; Newark (EWR, zone 1) is
  almost never a pickup zone for NYC-licensed trips (56 trips in three years), so it is an
  edge case, not a forecasting target worth reading into.
- **Unknown zones.** 30,719 trips (0.004%) have pickup zone 264/265 (unknown / outside NYC) and are
  rejected, not imputed.

## When the data is available (forecast feature availability)

TLC publishes each month's file after the month ends, with a delay. The forecasting features use
completed-trip counts and wait times up to the forecast origin hour, which only the operator
itself has in real time. So the forecasting results answer: *how well could an operator with
its own live completed-trip feed forecast 1-24 h ahead?* They are a historical replay of that
setting, **not** what anyone could do with the public files alone, where the most recent usable
data is weeks old. A public-data-only forecaster would have to rely on seasonal profiles and is
not evaluated here.

## Known structural breaks to handle, not hide

- Manhattan Central Business District congestion pricing from January 2025 (a new fee column
  appears in 2025 files): expect level shifts in Manhattan pickups and in fare features.
- Holidays, weather, major events: not in the trip data; any external covariates must be public
  and available *before* the forecast time (no leakage).
