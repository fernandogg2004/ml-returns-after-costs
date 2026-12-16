"""Method and limits: what the results justify, the deviations, and where to read more."""

from __future__ import annotations

import results as rs
import streamlit as st

st.title("Method and limits")
st.markdown(
    "Hypotheses, test levels and policy settings were registered before any out-of-sample "
    "result was seen. Policy parameters were chosen on 2000–2011, the tests use 2012–2023, "
    "and the last 36 months were opened once at the end. Uncertainty comes from a two-level "
    "stationary bootstrap of whole months in which every policy runs on the same paths, with "
    "simultaneous bands over the ten capital levels."
)

st.subheader("What the results justify")
st.markdown(
    "- With these forecasts and frictions, the no-trade band has a higher after-tax CE than "
    "monthly rebalancing for every initial capital up to €10,000 (simultaneous 95%).\n"
    "- This design cannot tell the policies that use the forecast apart from the passive plan "
    "at any capital level."
)
st.subheader("What they do not justify")
st.markdown(
    "- That machine-learning signals have no value: H4 is a non-rejection with conservative "
    "bands, and the forecast's own contribution inside P2 and P3 is positive at the point "
    "estimate.\n"
    "- That the passive plan is better: no band lies below zero.\n"
    "- That the €1 fee is what makes rebalancing costly: it is about a fifth of the gap at "
    "€1,000.\n"
    "- Anything about real sector ETFs, other years' tax law or another broker."
)

st.subheader("Deviations from the pre-registration")
DEVIATIONS = [
    ("D-001", "The savings-plan fee €0 is primary; €1 is a sensitivity."),
    ("D-002", "Industry portfolios replace single stocks after the free-data gate failed."),
    ("D-003", "The 2025–26 tax law is applied to every simulated year."),
    ("D-004", "H1 is two-sided; quintile instead of decile sorts."),
    ("D-005", "An extra one-month purge between training and validation."),
    ("D-006", "The spread comes from the Xetra Liquidity Measure."),
    ("D-007", "The policy covariance uses euro returns from 2003-12."),
    ("D-008", "P4 becomes exploratory."),
    ("D-009", "A two-year horizon is added as a secondary analysis."),
    ("D-010", "The first confirmatory launch was aborted with no output and relaunched."),
    ("D-011", "The fee-zero scenario was rerun after a forced-sale fix."),
]
st.dataframe([{"id": i, "deviation": t} for i, t in DEVIATIONS], hide_index=True)

st.subheader("Read more")
pdf = rs.ROOT / "paper/main.pdf"
st.download_button("Download the paper (PDF)", pdf.read_bytes(), file_name="paper.pdf",
                   mime="application/pdf")  # fmt: skip
st.markdown(
    "The result notes are in `docs/results/`, the specifications in `docs/math/`, and the "
    "experiment log in `experiments/log.csv`."
)
