# ADR-0010: Streamlit app over a typed FastAPI read API

- Status: Accepted
- Date: 2026-12-06

## Context
The science phases (forecasting study, reliability, simulated fleet) are complete, so an interface
no longer decorates unvalidated models (CLAUDE.md rule 5). The interface must never show a number
that was not computed by the pipeline, and must say whether each number is observed, forecast,
evaluation or simulated.

## Decision
- **Serving build** (`metropulse serving`) re-aggregates computed outputs into compact files with
  a manifest of input SHA-256s; zone geometry comes from the TLC shapefile reprojected to WGS84.
- **FastAPI** is read-only over artifacts (whitelisted tables, no free-form paths) plus one compute
  route that runs the simulator. Every response has `provenance` and `sources`.
- **Streamlit** reads only through the API contracts: over HTTP when `METROPULSE_API_URL` is set
  (compose), or the same app in-process otherwise (single-process runs and tests).
- **PyDeck** for choropleths and OD arcs (quantile bins on one sequential ramp; side-by-side maps
  share bins); **Plotly** for charts with one template matching the report figures.
- **Containers:** one image, two commands; data and reports mounted read-only; ports bound to
  localhost.

## Consequences
The API is the single source for the app and is fully testable with a synthetic artifact set.
Running the simulator takes 2-20 s per policy, so scenario results are cached by request. The
container setup is written but was not built on the development machine.
