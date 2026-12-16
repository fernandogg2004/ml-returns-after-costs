"""Point-in-time truncation of panel inputs (data_layer.md §7.1, the no-future-data test).

``truncate(inp, t)`` keeps only information available at the end of month t:
  monthly and daily series dated ≤ end of t; ECB fixings ≤ end of t; FRED monthly ≤ t;
  annual BE/ME rows of formation year y only once July y ≤ t (the availability rule).
Rebuilding the panel from ``truncate(inp, t)`` must reproduce every feature of row t.
This tests our pipeline's F_t-measurability. It cannot detect look-ahead inside the source
files themselves (e.g. revisions by French); those are documented in docs/bias_report.md.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from project.data.panel import Inputs

LABEL_COLUMNS = ("r_next_usd", "r_next_eur", "r_next_dm", "label_is_eur")


def truncate(inp: Inputs, t: pd.Period) -> Inputs:
    end = t.end_time  # last instant of month t
    last_formation_year = t.year if t.month >= 7 else t.year - 1

    def monthly(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[pd.PeriodIndex(df.index) <= t]

    def daily_frame(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[pd.DatetimeIndex(df.index) <= end]

    def daily_series(s: pd.Series) -> pd.Series:
        return s.loc[pd.DatetimeIndex(s.index) <= end]

    years = pd.PeriodIndex(inp.be_me.index)
    return replace(
        inp,
        r_m=monthly(inp.r_m),
        r_d=daily_frame(inp.r_d),
        mkt_d=daily_series(inp.mkt_d),
        mkt_m=inp.mkt_m.loc[pd.PeriodIndex(inp.mkt_m.index) <= t],
        be_me=inp.be_me.loc[years.year <= last_formation_year],
        size=monthly(inp.size),
        nfirms=monthly(inp.nfirms),
        x=daily_series(inp.x),
        macro=monthly(inp.macro),
    )


def feature_rows(panel: pd.DataFrame, t: pd.Period) -> pd.DataFrame:
    """Row block for month t without label columns (labels legitimately need t+1)."""
    in_month = pd.PeriodIndex(panel.index.get_level_values("month")) == t
    block = panel.loc[in_month].droplevel("month")
    return block.drop(columns=list(LABEL_COLUMNS))
