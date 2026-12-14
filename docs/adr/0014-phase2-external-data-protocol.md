# ADR-0014: Phase 2 external data, point-in-time joins and ablation protocol

- Status: accepted (pre-registered 2026-12-09, before any external data was downloaded)
- Builds on: ADR-0004 (temporal validation), ADR-0013 (Phase 1 protocol)

## Context
Every current feature is either a lag of the trip panel or a calendar fact. Demand also responds
to weather, events, transit disruption, the congestion toll, flights and road closures. External
data only helps if it would have been available when a forecast was made. A feature built from
information published after the origin makes backtests look better than any live forecast
could be.

## Decision

**Forecast setting (unchanged).** A row is (origin hour o, zone, horizon h ∈ {1, 6, 24}) with
target = trips at o + h. An external value may enter a row only if it was **available at or
before o**. Each external record is stored with an explicit `available_at` timestamp (UTC
converted to New York local time, as the panel is). Joins are as-of joins on `available_at ≤ o`.
Facts scheduled in advance (calendars, published game times, the toll start date) are available
from their publication date, which is before the 2024–2026 periods used here.

**Sources and their availability rule.**

| Group | Source | Licence | `available_at` |
|---|---|---|---|
| `weather_obs` | NOAA GHCNh hourly: Central Park, LaGuardia, JFK | US public domain | observation time + 1 h (reporting delay) |
| `weather_fcst` | Open-Meteo Previous Runs API, `*_previous_day2` series (forecast for hour t made by the run two days earlier) | CC BY 4.0 (non-commercial free tier) | t − 48 h + 6 h run latency = t − 42 h, so always ≤ o for h ≤ 24 |
| `calendar_ext` | NYC public school calendar; major observances (computed) | public | published before each school year |
| `sports` | MLB, NBA, NHL schedules for NYC home teams; NFL at MetLife | personal non-commercial use; raw files never committed | scheduled start time, published before each season |
| `transit` | MTA Service Alerts (data.ny.gov `7kct-peq7`) | NY Open Data | alert posting time |
| `congestion` | Toll start date 2025-01-05 (known in advance); MTA Congestion Relief Zone entries (`t6yz-b64h`), hourly | NY Open Data | flag: always; entries: end of the hour + 1 h |
| `airport` | BTS on-time file: scheduled arrivals and departures per hour at JFK and LGA; PANYNJ monthly passengers | public domain / public | BTS: schedule time (see caveat); PANYNJ: last day of the following month |
| `road_closures` | NYC DOT closures by intersection (`478a-yykk`) | NYC Open Data | permit issue date where present, else the start of work (see caveat) |
| `permitted_events` | NYC permitted events (`bkfu-528j`, `tvpp-9vvx`) | NYC Open Data | event start date − 7 days (permits are issued before events; see caveat) |

Concerts and other ticketed entertainment: no free source has historical listings with
timestamps, so this category is reported as **unavailable** rather than approximated.

**Known near-point-in-time caveats (stated, not hidden).**
- BTS lists the flights that were actually scheduled on the day, including cancelled ones. A
  schedule change made within days of the flight leaks slightly.
- Sports: postponed games keep their original scheduled time only if the source still lists it.
  Whatever the source lists is used, and the report says how many games moved.
- Road closures and permitted events: if an issue date is missing, a fixed lead is assumed. The
  report gives the share of records that relied on the assumption.

**Diagnostic ceiling, never eligible.** `weather_oracle` uses the observed weather at the
target hour. It bounds what perfect weather knowledge could add and is reported separately. It
cannot be adopted.

**Ablation design.**
- Base model: the incumbent LightGBM recipe (original tuned parameters, the Phase 1 feature
  list). Phase 2 therefore does not depend on Phase 1's outcome.
- Folds: the four Phase 1 selection origins (2025-02-01, 05-01, 08-01, 11-01), each with a
  364-day training window, the last 14 days for early stopping, and a 28-day test.
- Arms: base, base + each group alone (9 arms), base + all groups, base + weather oracle.
- Every arm is scored on the same rows. Each external column is NaN where its source has no
  data (for example toll entries before 2025-01-05, forecasts before 2024-01). LightGBM handles
  missing values natively. No row is dropped to suit a source.

**Adoption rule (fixed before results).** A group is retained only if all three hold:
- Its simultaneous (Bonferroni over the 9 groups, block bootstrap, 7-day blocks, 2,000
  replicates) interval for the all-zone MAE ratio against the base lies entirely below 1.
- Neither the low-volume nor the near-holiday interval lies entirely above 1.
- It costs less than 3× the base fit time. Groups above that need an upper bound below 0.99.

The retained set is then fitted together. It is adopted only if it passes the same rule against
the base. Otherwise the single passing group with the lowest MAE is adopted. If no group
passes, no external data enters the model, and that is the result.

**Holdout.** Under the ADR-0013 amendment of 2026-12-09, the 2026-01..2026-10 period is scored
once, after both Phase 1 and Phase 2 choices are frozen. The adopted external columns are added
to every member of the Phase 1 winner's recipe. The holdout code refuses to run until the
Phase 2 decision file exists.

**Reported per group:** rows covered, share of NaN, download size, fit-time cost, MAE ratio
with its simultaneous interval, and the borough and holiday slices.

## Consequences
- Weather forecasts at a two-day lead are staler than a live system would use. This
  understates what forecasts could add, which is the safe direction.
- Four 28-day folds in 2025 give limited power for rare-event groups (snowstorms, playoff
  games). A group can be useful and still fail the rule. The report states the interval
  rather than calling such a group useless.
- The toll started in 2025-01, so for the first folds its training window is mostly before the
  toll. Its effect is estimated from few post-toll weeks.

## Amendments made while fetching, before any ablation result existed (2026-12-09)
1. **Observed weather delay.** Observations are grouped into local clock hours and treated as
   available 2 h after the hour starts, so an hour is never used before it has fully passed.
   This is stricter than the "+1 h" above.
2. **Road closures: unavailable.** The NYC DOT closure datasets hold only current closures
   (374 records still active on 2026-12-09, none with an issue date). The permit dataset with
   history (`tqtj-sjs8`) refused API queries. The group is reported as unavailable and is not
   approximated. The Bonferroni family is the number of groups actually tested (8).
3. **Schedule lead.** Sports and BTS flight times are treated as known 30 days ahead. Real
   schedules appear months ahead. Every horizon here is at most 24 h, so the choice never
   decides whether a value is admitted; it only keeps `available_at` explicit.
4. **Alert archive end.** The MTA alert archive stops at 2026-08-11. Alert counts are NaN, not
   zero, for origins outside the archive.
5. **Weather forecast archive.** The Open-Meteo day-2 series has nulls for mid-December 2023 to
   January 2024. That falls before every selection fold's training window (earliest
   2024-02-02).
6. **Permitted events.** Only events that close a street are used: full street closures, and
   sidewalk-and-street closures. Counts are by borough, because the records carry no
   coordinates.

## Amendments after the results (2026-12-13, independent check)
7. **Registered inputs that were never built.** The NYC public-school calendar (`calendar_ext`) and
   the Port Authority monthly passengers (`airport`) are not in the feature groups. The groups
   tested are narrower than the table above, and their results do not cover those inputs.
8. **Registered outputs not reported.** The borough slices and the number of moved games. Games the
   source marks as postponed are counted at their listed time; only cancelled games are dropped.
   Sports was not adopted, so no forecast depends on this.
