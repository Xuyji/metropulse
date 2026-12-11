"""Reproducibility & Limitations: how every number can be rebuilt, what it rests on, and what
it does not show."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from metropulse.ui.theme import badge, demote, get, load, page

DOCS = Path(__file__).resolve().parents[2] / "docs"

page("Reproducibility & Limitations", "Can the numbers be rebuilt, what do they rest on, and what do they "
     "not show?")  # fmt: skip

r = load(lambda: get("/reproducibility"), "reproducibility records")
if r:
    badge("evaluation", r["sources"])
    st.header("Re-running the study")
    if r["reproductions"]:
        rep = pd.DataFrame(r["reproductions"])
        st.dataframe(rep, hide_index=True, width="stretch")
        st.caption("A reproduction reruns the pipeline at one commit and compares every result table with the "
                   "committed ones: same shape and columns, and every numeric value within a relative difference "
                   "of 1e-9. Wall-clock timing columns are left out (they never repeat).")  # fmt: skip
    else:
        st.info("No reproduction run recorded yet (`metropulse --profile study reproduce`).")

    st.header("Holdout status")
    h = r["holdout"]
    st.markdown(("**The 2026 holdout has been started (it runs once).** " if h["started"] else "**The 2026 holdout has not been "
                 "scored yet.** ") + h["note"])  # fmt: skip

    st.header("Machine and software")
    env = r["benchmark_environment"]
    if env:
        st.caption(
            f"From {r['benchmark_source']}. Nothing in this project ran on more than one machine."
        )
        pk = env.pop("packages", {}) or {}
        st.dataframe(pd.DataFrame([{"Item": k, "Value": str(v)} for k, v in env.items()]
                                  + [{"Item": f"package {k}", "Value": v} for k, v in pk.items()]),
                     hide_index=True, width="stretch")  # fmt: skip
    else:
        st.info("No benchmark run recorded yet (`uv run python benchmarks/run.py`).")

    st.header("Data lineage")
    st.caption("Every artifact, the function that builds it and what it reads (docs/lineage.md).")
    st.dataframe(pd.DataFrame(r["lineage"]), hide_index=True, width="stretch", height=420)

st.header("Limitations")
for name in ("data_limitations.md",):
    path = DOCS / name
    if path.exists():
        with st.expander("Data limitations", expanded=True):
            st.markdown(demote(path.read_text(encoding="utf-8")))
st.markdown("""
- **Historical replay.** TLC publishes trips months later; nothing here is a live feed or a deployed system.
- **Completed trips only.** Demand that went unserved is invisible, so shortages are understated.
- **Simulations are simulations.** Fleet supply, costs and capacities are assumptions; simulated gains are
  not observed savings.
- **Observational policy data.** The congestion pricing estimate is called causal only if every
  pre-registered check holds; otherwise it is an association.
- **One machine.** Benchmarks and Spark ran in local mode on the machine listed above; no cluster.
""")
