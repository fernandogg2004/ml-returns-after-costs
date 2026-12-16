"""Entry point: everyone's view, the Under-the-hood pages, and the capital selector.

Run from the repository root:  uv run streamlit run app/Home.py
Read-only: every number comes from a committed file under experiments/ (app/results.py).
"""

from __future__ import annotations

import results as rs
import streamlit as st
import ui

st.set_page_config(page_title="Can a computer's stock tips help a small saver?",
                   layout="centered", initial_sidebar_state="collapsed")  # fmt: skip

# Everyone's view first; the technical pages live in the sidebar, which starts closed and opens
# with Streamlit's own button at the top left.
PAGES = {
    "": [st.Page("views/story.py", title="The story, in plain words", default=True)],
    "Under the hood": [
        st.Page("views/answer.py", title="The formal answer"),
        st.Page("views/policies.py", title="The five policies"),
        st.Page("views/why.py", title="Why"),
        st.Page("views/robustness.py", title="Robustness"),
        st.Page("views/forecasts.py", title="The forecasts"),
        st.Page("views/holdout.py", title="The holdout"),
        st.Page("views/live.py", title="The live record"),
        st.Page("views/method.py", title="Method and limits"),
    ],
}

with st.sidebar:
    st.select_slider("Initial capital C₀ (technical pages)", options=rs.grid(), value=1000.0,
                     key="c0", format_func=ui.eur,
                     help="The ten pre-registered grid points. Every investor also adds €100 a "
                          "month for ten years.")  # fmt: skip
    st.caption("Read-only view of committed results. It favours no strategy.")

st.navigation(PAGES).run()
