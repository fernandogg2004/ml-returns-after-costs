"""Robustness: the 22 secondary scenarios at the chosen capital, and the value of information."""

from __future__ import annotations

import charts
import results as rs
import streamlit as st
import ui

st.title("Robustness")
c0 = ui.capital()

st.subheader(f"22 scenarios at {ui.eur(c0)}")
st.markdown(
    "Each scenario changes one thing in the primary set-up: the fee, the spread, the plan fee "
    "or day, the contribution, risk aversion, the horizon, a reading of the tax law, the "
    "forecast. They share simulated paths, so they are not independent replications, and "
    "no single band that excludes zero is a finding on its own."
)
key = st.radio("Comparison", list(rs.COMPARISONS), format_func=rs.COMPARISONS.get,
               index=2, horizontal=True, key="rob_cmp")  # fmt: skip
s = rs.scenarios(c0)
st.altair_chart(charts.forest_chart(s, key), width="stretch")
st.caption("R0 is the baseline. h240's band is wider than the axis and is cut at its edges.")
ui.source("secondary", rs.SEC / "R0.yaml")
ui.numbers(s[s.comparison == key].round(1))

st.subheader("The forecast's own contribution")
st.markdown(
    "Each policy is run again with a zero forecast, so its target is the minimum-variance "
    "portfolio. The difference is what the machine-learning forecast adds inside that policy."
)
v = rs.voi()
st.altair_chart(charts.lines_chart(v, "policy", "delta_pct", "CE(M5) − CE(M0), % of money paid in",
                                   charts.POLICY, c0, band=("lower_pct", "upper_pct")),
                width="stretch")  # fmt: skip
ui.source("secondary", rs.SEC / "contrasts.yaml")
ui.numbers(v.round(1))
