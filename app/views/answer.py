"""The answer: the two confirmatory hypotheses at the reader's capital, then over the grid."""

from __future__ import annotations

import charts
import pandas as pd
import results as rs
import streamlit as st
import ui

st.title("Does a machine-learning signal pay for a small investor?")
st.markdown(
    "A Spanish investor starts with €50 to €50,000, adds €100 a month for ten years, pays €1 per "
    "order and capital-gains tax under FIFO and the two-month rule. Five policies are compared "
    "by after-tax certainty equivalent (CE, risk aversion γ = 5): a passive market savings plan "
    "(P0), and four policies that trade 49 industries towards a machine-learning target."
)

c0 = ui.capital()
b = rs.bands()
here = b[b.c0 == c0].set_index("comparison")
WHAT = {"P2-P0": ("steering only new money (P2)", "the passive plan (P0)"),
        "P3-P0": ("the no-trade band (P3)", "the passive plan (P0)"),
        "P3-P1": ("the no-trade band (P3)", "monthly rebalancing (P1)")}  # fmt: skip


def sentence(key: str, r: pd.Series) -> str:
    a, z = WHAT[key]
    band = f"{ui.eur(r.lower)} to {ui.eur(r.upper)}"
    lead = (f"**{r.label}** ({r.hypothesis}): Δ̂ = {ui.eur(r.delta)}, "
            f"{ui.pct(r.delta_pct)} of the money paid in. "
            f"Simultaneous {r.level:.1%} band {band}.")  # fmt: skip
    if r.lower > 0:
        return f"{lead} The band lies above zero: {a} has the higher CE than {z} here."
    if r.upper < 0:
        return f"{lead} The band lies below zero: {z} has the higher CE here."
    return f"{lead} The band contains zero: the data cannot tell {a} from {z} here."


st.subheader(f"At {ui.eur(c0)} of initial capital")
for key in ("P2-P0", "P3-P0", "P3-P1"):
    st.markdown(sentence(key, here.loc[key]))
st.markdown(
    "A band that contains zero is not evidence that two policies are equal: no equivalence "
    "margin was registered, and these bands are wide."
)

st.subheader("Across the capital grid")
st.altair_chart(charts.bands_chart(b, c0), width="content")
ui.source("confirmatory", rs.CONF)
ui.numbers(b[["label", "hypothesis", "c0", "delta", "lower", "upper", "delta_pct",
              "excludes_zero"]].round(1))  # fmt: skip
