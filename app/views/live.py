"""The live record (Phase 7, docs/math/live_record.md): what each frozen policy would hold, decided
before the month's returns exist, and how the paper accounts have done since. Descriptive only."""

from __future__ import annotations

import charts
import pandas as pd
import results as rs
import streamlit as st
import ui

import live

st.title("The live record")
st.markdown(
    "Since October 2026 a scheduled job runs the frozen pipeline on GitHub. Each month, as soon "
    "as new data is published, it writes down what every policy would hold next month, before "
    "that month's returns exist, then settles the month once they are published. Nothing here "
    "is invested, and nothing in the record can be changed afterwards: each line carries a hash "
    "of the one before."
)
lv = live.load()
if not lv.decides:
    st.info(
        "This computer has no copy of the record yet. Fetch it with "
        "`git fetch origin live-record`, then reload the page."
    )
    st.stop()

last = lv.decides[-1]
month = pd.Period(last["origin"], "M") + 1
c1, c2, c3 = st.columns(3)
c1.metric("Decisions recorded", len(lv.decides))
c2.metric("Months settled", len(lv.settled))
c3.metric("Latest decision is for", month.strftime("%b %Y"))
if last["late"]:
    st.warning(f"The decision for {month} was made after that month's data was already "
               "published, so it is marked late and does not count as out of sample.")  # fmt: skip

left, right = st.columns(2)
c0 = left.selectbox("Starting amount", live.C0S, index=1, format_func=ui.eur)
gamma = right.selectbox("Risk profile γ", live.GAMMAS, index=1, format_func=lambda g: f"{g:g}",
                        help="Risk aversion: higher γ cares more about losses. γ = 5 is the "
                             "primary profile.")  # fmt: skip

st.subheader(f"What each policy would hold in {month.strftime('%B %Y')}")
h = live.holdings(last, c0, gamma)
pol = st.radio("Policy", list(rs.NAMES), horizontal=True,
               format_func=lambda p: f"{p} · {rs.NAMES[p]}")  # fmt: skip
st.altair_chart(charts.live_holdings_chart(h[h.policy == pol]), width="stretch")
st.caption(
    "Holdings right after the month's first trades, valued at the previous month's closing "
    "prices. They describe what the frozen rule would do; they are not advice. P4 is "
    "exploratory, and its orders are stored as the solver returned them on GitHub's machine."
)
ui.numbers(h.assign(share=h.share.round(4), eur=h.eur.round(2)))

st.subheader("How the paper accounts have done")
d = live.paths(lv, c0, gamma)
if d.empty:
    st.info(
        f"No month has been settled yet. {month.strftime('%B %Y')} is settled once its returns "
        "are published, usually in the first half of the following month."
    )
else:
    st.altair_chart(charts.live_paths_chart(d), width="stretch")
    st.caption("The dashed line is the money paid in so far. One short path: it shows what "
               "happened, not what to expect.")  # fmt: skip
    ui.numbers(d.round(2))
    s = lv.summary[(lv.summary.c0 == c0) & (lv.summary.gamma == gamma)]
    ui.numbers(s.drop(columns=["account"]).round(2), "Show costs, taxes and orders")
    ic = lv.ic
    st.markdown(
        f"Forecast quality so far: the average monthly rank correlation (IC) of the M5 forecast "
        f"is {ic.ic_M5_lgbm.mean():+.3f} over {len(ic)} month(s). In the study it was about "
        "+0.02, too small to tell apart from luck even over 24 years."
    )
    ui.numbers(ic.round(3), "Show the monthly IC")

st.caption(
    f"{ui.STATUS['descriptive']} Out of sample by construction, but not calendar-tradable: each "
    f"decision uses the month's own closing prices, published some days later. Source: "
    f"{lv.source}."
)
