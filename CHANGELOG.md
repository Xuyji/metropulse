# Changelog

## 1.0.0 (2026-12-22)

First release. A finished study of hourly Uber and Lyft pickups in New York City's 263 taxi zones, from
715.5 million public trip records (2023–2025), with a 2026 test scored once.

### Results

| Question | Result |
|---|---|
| Forecast error, 2025 test year scored once | WAPE 10.3% at 1 hour, 0.67× the seasonal-naive error (95% interval 0.63–0.71) |
| Skill on January–October 2026 against 2025 | 0.993× (0.919–1.071): no detectable change. Raw error rose from 11.1% to 11.8% |
| 80% interval coverage in 2026 | 79.4% (77.9–80.7%), averaged over all zones and hours |
| Monthly retraining in 2026 | No detectable gain: 1.004× (1.000–1.008) the frozen model's error |
| Congestion charge | Pickups in the zone fell 14.3% relative to the outer boroughs. The causal checks fail, so this is an association |
| Forecast-driven vehicle positioning | Better than a static plan in 5 of 7 periods, worse over the year-end holidays. **SIMULATED** |

### In this release

- [Dashboard](https://xuyji.github.io/metropulse/site/index.html) with the 2026 test and a forecast explorer for
  all 263 zones, in two periods of 2025.
- [Recorded walkthrough](https://xuyji.github.io/metropulse/docs/media/walkthrough.webm) of that dashboard.
- Pipeline, models, API, app, tests, and every result file the reports quote.

### Limits

- A replay of historical public data. Nothing is deployed, and no business impact is claimed.
- Fleet results depend on assumed supply and costs. There is no public data on either.
- Citywide coverage hides weak zones. In 2025 the 80% intervals covered 52.9% of hours at LaGuardia and 59.5% at JFK.
- The explorer stops at 2025, because the 2026 run saved summary results and not each hour's forecast.
- 2026 has now been used. Any later modelling choice needs newer data to be tested fairly.

### Provenance

- The model, interval method, questions and thresholds were frozen and hashed before 2026 was scored (model SHA-256
  `b6802076a712…`, frozen at commit `662f3e9`). It was scored at commit `f4beacf` with no uncommitted code changes.
- The 2026 run was interrupted once before any result was written, and restarted from the same freeze. One p-value
  (the simulated comparison) was later corrected. Both are recorded in
  [incidents.json](reports/generated/actual/extended/phase9/incidents.json).
- Result files made before this release record version 0.0.1. They were not regenerated.
- Commits, configurations, seeds and data hashes for every result: [provenance.md](docs/provenance.md).
