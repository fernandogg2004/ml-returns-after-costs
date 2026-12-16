"""Shared page pieces: the capital selector, the status-and-source line, number tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import results as rs
import streamlit as st

STATUS = {
    "confirmatory": "Confirmatory: pre-registered test, simultaneous bands.",
    "secondary": "Secondary: nominal pointwise bands, no multiplicity correction.",
    "diagnostic": "Diagnostic: explains the confirmatory results; tests nothing.",
    "exploratory": "Exploratory (D-008): reported, not tested.",
    "descriptive": "Descriptive: one realized path, no inference.",
}


def eur(x: float) -> str:
    """Euro amount with a true minus sign: −€1,183 / €7,965."""
    return f"{'−' if x < 0 else ''}€{abs(x):,.0f}"


def pct(x: float) -> str:
    """Signed percentage with a true minus sign: −7.8% / +61.3%."""
    return f"{'−' if x < 0 else '+'}{abs(x):.1f}%"


def capital() -> float:
    """The C0 the reader chose in the sidebar (default €1,000, the calibration point)."""
    return float(st.session_state.get("c0", 1000.0))


def source(status: str, *paths: Path) -> None:
    """One caption under a view: what kind of result it is and where it comes from."""
    files = ", ".join(f"`{p.relative_to(rs.ROOT).as_posix()}` (run {rs.commit(p)})" for p in paths)
    st.caption(f"{STATUS[status]} Source: {files}.")


def numbers(d: pd.DataFrame, label: str = "Show the numbers") -> None:
    """The table view behind a chart (dataviz: identity never by colour alone)."""
    with st.expander(label):
        st.dataframe(d, hide_index=True, width="stretch")
