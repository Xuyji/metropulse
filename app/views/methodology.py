"""Research & Methodology: the project's own documents, rendered in place."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from metropulse.ui.theme import demote, get, load, page

DOCS = Path(__file__).resolve().parents[2] / "docs"


page("Research & Methodology", "Methods, assumptions, data documentation, limitations and how to reproduce "
     "every number in this app.")  # fmt: skip

SECTIONS = {
    "Statistical methods": ["research_report.md", "reliability.md"],
    "Decision model and assumptions": ["optimization.md", "decision_memo.md"],
    "Dataset documentation": ["data_quality.md", "architecture.md"],
    "Limitations": ["data_limitations.md", "monitoring.md"],
}

tabs = st.tabs([*SECTIONS, "Reproducibility", "Provenance"])
for tab, files in zip(tabs, SECTIONS.values(), strict=False):
    with tab:
        for name in files:
            path = DOCS / name
            if path.exists():
                with st.expander(
                    name.replace("_", " ").removesuffix(".md").capitalize(),
                    expanded=name == files[0],
                ):
                    st.markdown(demote(path.read_text(encoding="utf-8")))
            else:
                st.warning(f"{name} is missing from {DOCS}")

with tabs[-2]:
    st.markdown("""
Every figure in this app is read from a file produced by these commands (see CLAUDE.md):

```bash
uv sync --extra ml --extra tracking --extra opt --extra api --extra app --extra geo
uv run metropulse --profile study ingest        # 36 monthly TLC files, checksummed
uv run metropulse --profile study warehouse     # DuckDB silver/gold, data-quality counts
uv run metropulse --profile study research      # EDA, tuning, CV, ablation, final 2025 test, report
uv run metropulse --profile study fleet         # SIMULATED fleet policies and sensitivity
uv run metropulse --profile pilot reliability   # intervals, drift, alerts (ML Observability)
uv run metropulse --profile study serving       # compact artifacts for this app
uv run uvicorn metropulse.api.main:app          # API on :8000, docs at /docs
uv run streamlit run app/main.py                # this app
```
Seeds are fixed in `configs/base.yaml`; model runs are tracked in MLflow (`data/mlflow/mlflow.db`).
""")

with tabs[-1]:
    prov = load(lambda: get("/provenance"), "provenance manifest")
    if prov:
        st.markdown("**Provenance classes used across the app**")
        for k, v in prov["classes"].items():
            st.markdown(f"- **{k}**: {v}")
        st.markdown("**Serving artifacts and the SHA-256 of their inputs**")
        st.json(prov["manifest"], expanded=False)
