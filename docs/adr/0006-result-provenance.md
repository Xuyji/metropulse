# ADR-0006: Separate actual results from synthetic results

- Status: Accepted
- Date: 2026-12-05

## Context
Some components cannot be evaluated on real data: the data has no supply side (allocation must assume a fleet), and anomaly detectors need known anomalies to measure recall. Mixing simulated numbers with measured ones would mislead readers.

## Decision
- Every generated artifact carries `provenance: actual | synthetic` in its metadata and lives under `reports/generated/actual/` or `reports/generated/synthetic/`.
- Synthetic artifacts record the assumptions and seed that produced them.
- API responses (Phase 9) and dashboard views (Phase 10) display the provenance label.
- Docs never state business impact; synthetic results are described as what-if scenarios.

## Consequences
Slightly more bookkeeping per artifact. Readers can always tell measured from simulated.
