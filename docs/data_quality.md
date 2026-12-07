# Data-quality rules (silver layer)

Implemented in `src/metropulse/warehouse.py`; counts per month land in
`reports/generated/actual/<profile>/warehouse_run.json`.

## Rejected (trip not counted)

A trip is rejected only when its **pickup zone or pickup hour is unknown**, because those are
the keys of every downstream table.

| Reason | Rule |
|---|---|
| `missing_pickup_time` | `pickup_datetime IS NULL` |
| `invalid_pickup_zone` | `PULocationID` outside 1..263 (264 = Unknown, 265 = Outside NYC) |
| `pickup_outside_file_month` | pickup month differs from the file's month (the file is the source of truth for its month; avoids double counting across files) |

## Flagged (trip still counted, problem recorded)

`dropoff_before_pickup`, `missing_request_time`, `pickup_before_request`, `wait_over_1h`, `missing_on_scene_time`,
`trip_time_mismatch_5min` (|dropoff − pickup − trip_time| > 300 s), `invalid_dropoff_zone`,
`nonpositive_miles`, `miles_over_100`, `trip_over_6h`, `negative_fare`.
These are counted per month. They do not change the completed-trip count because the trip
still happened at a known zone and hour.

Observed on real data (2023-01, before writing the rules): 1.2% of trips have pickup before
request; 26% have no `on_scene_datetime`; 992 of 18.5M have pickup zone 264/265. TLC does not
document why a pickup can precede its request, so those trips are excluded from wait-time
statistics but kept in volume counts.

## Wait time

Valid when `request_datetime` exists and `0 <= pickup − request <= 3600 s`. Only completed
trips exist in the data, so the wait distribution is conditional on completion.

## Duplicates

**No de-duplication.** HVFHV rows carry no trip ID, and two different trips can share every
column at the published precision (same zones, same second, same fare). Deleting identical rows
would undercount real trips. Identical rows are kept; a test asserts that an identical pair is
counted twice.

## Time zones and DST

Timestamps are naive NYC wall-clock times (no offset stored). Hours are wall-clock hours.
- Spring-forward hour (e.g. 2025-03-09 02:00) does not exist: status `dst_gap`, trips NULL.
- Fall-back hour (e.g. 2024-11-03 01:00) occurs twice and naive timestamps cannot tell the two
  apart: status `dst_overlap`, trips NULL, excluded from training and evaluation. On real data
  that hour held 54,528 trips vs 43,668 in the same hour a week earlier, and the next hour
  (02:00) was unusually low (21,164 vs 36,010), so neither a halving nor a doubling rule fits.
- Evidence that timestamps are wall-clock and `trip_time` is physical seconds: in 2024-11,
  9,799 trips picked up in the 01:00 hour of 2024-11-03 have `trip_time` exactly 3,600 s longer
  than dropoff − pickup, and the month has 9,653 trips that end "before" they start in
  wall-clock time (every other pilot month has 0 or 1). They are real trips, so `dropoff_before_pickup` is a flag, not a rejection. (An earlier version of
  this pipeline rejected them; fixed before any results were reported.)

## Missing data vs zero

A zone-hour with no trips is a **genuine zero** when the city as a whole has trips that hour.
If the whole city has no trips in an hour, the hour is **missing data** (`no_data`, NULL), not
zero. Features use NaN for missing hours; targets that are missing are dropped, never set to 0.
