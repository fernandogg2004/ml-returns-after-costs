"""The forecasts: Layer A tests and the monthly information coefficient."""

from __future__ import annotations

import results as rs
import streamlit as st
import ui

st.title("The forecasts")
st.markdown(
    "The information coefficient (IC) is the monthly rank correlation between a forecast and "
    "next month's industry returns. Over 2000–2023 no single characteristic and neither model "
    "clears the pre-registered multiple-testing correction, and LightGBM does not beat ridge."
)
st.subheader("Each characteristic on its own (H1)")
st.dataframe(rs.h1().round(4), hide_index=True)
ui.source("confirmatory", rs.H1)

st.subheader("The two models, and the holdout")
st.dataframe(rs.layer_a().round(4), hide_index=True)
ui.source("confirmatory", rs.H1M, rs.HOLD)

st.subheader("The IC month by month")
st.image(str(rs.ROOT / "paper/figures/ic_series.png"),
         caption="Thin lines: monthly IC; thick: 12-month mean; shaded: holdout. "
                 "Figure from scripts/reporting/figures.py.")  # fmt: skip
