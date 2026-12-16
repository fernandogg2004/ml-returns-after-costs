"""The holdout: one realized path, opened once after the procedure was frozen."""

from __future__ import annotations

import charts
import results as rs
import streamlit as st
import ui

st.title("The holdout, 2023-10 to 2026-09")
st.markdown(
    "The last 36 months were kept unread until the whole procedure was frozen in a commit, then "
    "run once. It is one three-year path, so it shows what happened, not what to expect."
)
c0 = ui.capital()
h = rs.holdout()
st.subheader(f"Wealth after tax at {ui.eur(c0)} of initial capital")
st.altair_chart(charts.holdout_chart(h, c0), width="stretch")
st.caption("The dashed line is the money paid in. P4 is exploratory.")
ui.source("descriptive", rs.HOLD)
ui.numbers(h[h.c0 == c0].round(0))
