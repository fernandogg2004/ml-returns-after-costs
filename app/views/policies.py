"""The five policies in plain words, and their certainty equivalents against capital."""

from __future__ import annotations

import charts
import results as rs
import streamlit as st
import ui

st.title("The five policies")
st.markdown(
    "All active policies aim at the same target portfolio: the long-only mean–variance mix of "
    "49 industries given the month's forecast and risk estimate. They differ in how they trade "
    "towards it."
)
POLICIES = [
    ("P0", "Passive plan", "Buys the market ETF with the initial capital, then a fee-free "
     "monthly savings plan. Never sells before the end."),
    ("P1", "Monthly rebalancing", "Every month, regular €1 orders take the whole portfolio "
     "back to the target, selling where needed."),
    ("P2", "Contributions only", "Invests the initial capital at the target, then steers only "
     "the €100 a month towards it through fee-free plans. Never sells."),
    ("P3", "No-trade band", "Like P2, but sells or buys an industry once its weight is more "
     "than 25 percentage points from target."),
    ("P4", "Single-period optimizer", "Each month solves a mixed-integer problem with fees, "
     "spreads, exact FIFO tax and at most five holdings. Exploratory (D-008)."),
]  # fmt: skip
for code, name, text in POLICIES:
    st.markdown(f"**{code}, {name.lower()}.** {text}")

st.subheader("Certainty equivalent against initial capital")
c = rs.ce()
st.altair_chart(charts.lines_chart(c, "policy", "ce_pct", "CE, % of money paid in",
                                   charts.POLICY, ui.capital()), width="stretch")  # fmt: skip
ui.source("confirmatory", rs.CONF)
ui.numbers(c[["policy", "c0", "ce", "ce_se", "ce_pct"]].round(1))

st.subheader("P4 against the others")
p = rs.p4()
st.markdown(
    "P4 ran at three capital levels on 20 × 20 paths. Its bands are nominal and wide; it is "
    "reported, not tested."
)
st.dataframe(p[["comparison", "c0", "delta", "lower", "upper"]].round(0), hide_index=True)
ui.source("exploratory", rs.P4E)
