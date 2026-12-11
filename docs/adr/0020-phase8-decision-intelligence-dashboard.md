# ADR-0020: Phase 8 decision-intelligence dashboard

- Status: accepted (2026-12-11)
- Builds on: ADR-0010 (Streamlit over a typed read API), ADR-0006 (provenance)

## Context
The app (ADR-0010) already serves an executive overview, geographic maps, a forecasting lab,
the fleet simulator, ML observability and the methodology docs, all read through the API from
computed artifacts with a provenance badge. Phases 1–7 added results that it does not show:
model selection, external data, the congestion-pricing study, interval methods, forecast-driven
allocation, monitoring and engineering. The public static page (GitHub Pages) works, but
predates those phases, and its headline trip count labels every input record (including
rejected rows) as "completed trips".

## Decision
- **Keep the architecture.** No new framework; Streamlit pages over the FastAPI read API.
- **One rule for every number:** it is read from a committed or generated artifact through a
  whitelisted API route, carries a provenance badge (historical, forecast, evaluation,
  simulated, reference) and names its source file. A page whose artifact is not built yet shows
  what is missing and the command that builds it. It never shows a placeholder value.
- **New pages:** *Policy Analysis* (Phase 3: estimates with the causal-language rule applied,
  checks, descriptive context) and *Reproducibility & Limitations* (reproduction check,
  lineage, environment, holdout status, data limits, what each result does not show).
- **Extended pages:** *Forecasting Lab* gains Phase 1 model selection, Phase 2 external data
  and Phase 4 interval methods; *Decision Optimizer* gains the Phase 5 policy comparison,
  hypotheses and Pareto frontiers next to the existing interactive simulator. Its controls
  remain fleet size, cost, minimum geographic service, demand shock, day and policies; the
  forecast horizon is a control on the Forecasting Lab, where forecasts are shown.
- **Accessibility:** every chart gets a table alternative ("table view" expanders), heading
  levels stay ordered, colour is never the only carrier of meaning (badges have text), and
  controls have labels. **Responsiveness:** Streamlit columns stack on narrow screens; wide
  tables scroll. **Loading:** API reads are cached per session (`st.cache_data`) and large
  tables are fetched only when their section is open. **Errors:** a missing artifact is a
  warning naming the build command; other failures are an error with the reason.
- **Public demo:** the static page is regenerated from the artifacts after the pipeline
  runs, and checked in a browser (charts render, controls respond, no console errors). Its
  trip count states what it counts.

## Consequences
Phases whose runs have not finished appear as "not built yet" until their artifacts exist; the
dashboard is complete only after the pipeline runs.
