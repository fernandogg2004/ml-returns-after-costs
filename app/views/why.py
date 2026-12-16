"""Why: how much of the forecast reaches each portfolio, and what the gaps are made of."""

from __future__ import annotations

import charts
import results as rs
import streamlit as st
import ui

st.title("Why the signal does not get through")
c0 = ui.capital()

st.subheader("The forecast barely reaches the portfolios")
st.markdown(
    "The transfer coefficient is the correlation between the forecast and the portfolio's active "
    "positions, in risk units: 1 means the portfolio bets exactly on the forecast, 0 means it "
    "ignores it. Even the target is at about 0.3. P2 and P3 steer only new money and hold "
    "what they bought, so theirs is close to 0."
)
t = rs.transfer()
st.altair_chart(charts.lines_chart(t, "policy", "median", "Transfer coefficient (median)",
                                   charts.POLICY, c0, band=("q10", "q90"), fmt=".3f"),
                width="stretch")  # fmt: skip
st.caption(
    "Lines: median over 200 simulated paths; shading: 10th to 90th percentile. "
    "P1 lies on the target line and P2 on P3: the numbers table separates them."
)
ui.source("diagnostic", rs.R0P)
ui.numbers(t.round(4))

st.subheader("What each gap is made of")
key = st.radio("Comparison", list(rs.COMPARISONS), format_func=rs.COMPARISONS.get,
               index=2, horizontal=True)  # fmt: skip
st.markdown(
    "Each friction is switched off in every combination on the same paths, and the Shapley "
    "value splits the CE gap between the fee, the spread, the tax and what is left with no "
    "frictions at all. The parts add up to the total."
)
s = rs.shapley(key)
st.altair_chart(charts.lines_chart(s, "part", "delta_pct", "Share of the gap, % of money paid in",
                                   charts.PART, c0, band=None), width="stretch")  # fmt: skip
ui.source("secondary", rs.SHAP)
ui.numbers(s[["part", "c0", "delta", "lower", "upper", "delta_pct"]].round(1))
