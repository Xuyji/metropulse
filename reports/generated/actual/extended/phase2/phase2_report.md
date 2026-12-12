# Phase 2 external data: profile `extended`

Protocol: docs/adr/0014-phase2-external-data-protocol.md. Development folds only (the selection origins); the unseen period is not used here.

Rule: ADR-0014: simultaneous all-zone interval vs base entirely below 1 (below 0.99 if fit time > 3x base); neither the low-volume nor the near-holiday interval entirely above 1. Family size 8 (Bonferroni).

## Sources

| Group | Rows | First available | Last available | Download MB |
|---|---|---|---|---|
| weather_obs | 34,421 | 2022-12-31 21:00:00 | 2026-12-05 15:00:00 | 209.0 |
| weather_fcst | 33,600 | 2022-12-30 06:00:00 | 2026-10-30 05:00:00 | 1.3 |
| sports | 2,167 | 2021-09-14 19:00:00 | 2027-08-27 15:10:00 | 97.3 |
| transit | 86,393 | 2023-01-01 00:27:00 | 2026-08-12 01:08:00 | 27.8 |
| congestion | 16,630 | 2025-01-05 02:00:00 | 2026-11-29 01:00:00 | 1.0 |
| airport | 65,712 | 2022-12-02 00:00:00 | 2026-08-31 23:00:00 | 1320.9 |
| permitted_events | 14,227 | 2022-12-25 11:00:00 | 2026-12-26 00:30:00 | 3.3 |

Not available: **concerts**: no free source lists historical concerts with timestamps; **road_closures**: NYC DOT closure datasets hold current closures only (no history before the snapshot); the permit dataset was not usable from the API.

## Ablation (MAE ratio vs base, simultaneous interval)

| Arm | All zones | Low-volume zones | Near holiday | MAE | Fit time vs base | Rule |
|---|---|---|---|---|---|---|
| weather_obs | 1.0832 [1.0432, 1.1412] | 1.0145 [1.0080, 1.0220] | 1.1843 [1.0329, 1.2760] | 12.8554 | 0.57x | fails |
| weather_fcst | 1.0440 [1.0195, 1.0717] | 0.9963 [0.9916, 1.0016] | 1.0772 [1.0479, 1.1321] | 12.3894 | 0.92x | fails |
| calendar_ext | 1.0052 [0.9719, 1.0346] | 0.9995 [0.9904, 1.0085] | 0.9419 [0.9106, 1.0131] | 11.9293 | 0.82x | fails |
| sports | 0.9988 [0.9943, 1.0031] | 1.0003 [0.9981, 1.0027] | 1.0030 [0.9923, 1.0264] | 11.8529 | 1.15x | fails |
| transit | 1.0132 [1.0037, 1.0248] | 1.0013 [0.9993, 1.0038] | 1.0292 [1.0091, 1.0433] | 12.0244 | 1.43x | fails |
| congestion | 1.0492 [1.0315, 1.0718] | 1.0076 [1.0023, 1.0135] | 1.0870 [1.0532, 1.1061] | 12.4511 | 1.10x | fails |
| airport | 1.0188 [1.0076, 1.0273] | 1.0036 [0.9997, 1.0068] | 0.9963 [0.9481, 1.0705] | 12.0912 | 1.26x | fails |
| permitted_events | 1.0016 [0.9945, 1.0112] | 0.9993 [0.9958, 1.0028] | 0.9767 [0.9636, 0.9811] | 11.8866 | 1.02x | fails |
| all_groups | 1.0840 [1.0591, 1.1137] | 1.0078 [1.0011, 1.0152] | 1.0939 [1.0115, 1.1789] | 12.8640 | 0.95x | informational |
| weather_oracle | 1.0299 [1.0052, 1.0571] | 0.9982 [0.9928, 1.0039] | 1.0949 [1.0775, 1.0999] | 12.2230 | 1.00x | ceiling only |

**Adopted:** none: no external group met the rule

## Coverage in the test windows

| Group | Column | Missing | Non-zero |
|---|---|---|---|
| weather_obs | wx_temp_obs | 0.0% | 99.8% |
| weather_obs | wx_precip_obs | 22.5% | 10.7% |
| weather_obs | wx_precip_obs_3h | 20.7% | 14.7% |
| weather_obs | wx_wind_obs | 0.0% | 99.6% |
| weather_obs | wx_visibility_obs | 0.0% | 100.0% |
| weather_obs | wx_snow_depth_obs | 98.4% | 1.6% |
| weather_fcst | fc_temp | 0.0% | 99.6% |
| weather_fcst | fc_precip | 0.0% | 13.1% |
| weather_fcst | fc_snowfall | 0.0% | 1.7% |
| weather_fcst | fc_wind | 0.0% | 100.0% |
| calendar_ext | observance | 0.0% | 1.7% |
| calendar_ext | days_to_holiday | 0.0% | 96.4% |
| calendar_ext | days_since_holiday | 0.0% | 96.4% |
| sports | game_zone_pre | 0.0% | 0.0% |
| sports | game_zone_post | 0.0% | 0.0% |
| sports | games_city | 0.0% | 22.1% |
| transit | subway_alerts_1h | 0.0% | 85.7% |
| transit | subway_alerts_3h | 0.0% | 97.8% |
| transit | subway_severe_3h | 0.0% | 6.2% |
| transit | bt_alerts_3h | 0.0% | 67.1% |
| congestion | toll_active | 0.0% | 100.0% |
| congestion | crz_entries_last | 0.0% | 100.0% |
| congestion | crz_entries_last_week | 0.0% | 100.0% |
| airport | flights_zone | 0.0% | 0.6% |
| airport | flights_city | 0.0% | 88.5% |
| permitted_events | street_events_borough | 0.0% | 18.4% |
| permitted_events | street_events_city | 0.0% | 39.6% |
| weather_oracle | wx_temp_target | 0.0% | 99.8% |
| weather_oracle | wx_precip_target | 22.9% | 10.5% |
| weather_oracle | wx_snow_depth_target | 98.4% | 1.6% |
