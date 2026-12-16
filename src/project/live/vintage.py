"""Live-record data vintages (docs/math/live_record.md §2, §7 l1).

A vintage is one download of every source S1-S5 made on run date tau, stored under
``<root>/<tau>/`` with its own MANIFEST.yaml (the snapshot protocol of data_layer.md §1, reused
unchanged). ``restrict`` cuts a vintage to the information set F_m of an origin m: monthly
and annual rows dated <= m, daily rows dated <= the last day of m. That cut is condition (iii)
of Proposition 1; nothing downstream reads a vintage except through it.
This is the only module of the record that touches the network (``download``); tests pass a
fake opener.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from project.data.panel import Inputs, load_inputs
from project.data.snapshot import Opener, _default_opener, snapshot

SOURCES = Path("config/data_sources_live.yaml")  # S5 via the FRED API (D-013)


def download(tau: str, root: Path, opener: Opener = _default_opener, tries: int = 3,
             wait: float = 60.0) -> Path:  # fmt: skip
    """Fetch every source into root/tau and return that folder. A network error is retried
    (tries attempts, wait seconds apart); snapshot resumes, so finished files are kept."""
    folder = root / tau
    for k in range(tries):
        try:
            snapshot(SOURCES, folder, tau, opener)
            return folder
        except OSError as e:  # URLError, timeouts and connection resets are all OSError
            if k == tries - 1:
                raise
            print(f"download attempt {k + 1} failed ({e}); retrying in {wait:g} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def restrict(inp: Inputs, m: pd.Period) -> Inputs:
    """F_m: rows dated <= m (monthly), <= m's year (annual), <= m's last day (daily)."""
    end = m.end_time

    def monthly(x: pd.DataFrame) -> pd.DataFrame:
        return x.loc[pd.PeriodIndex(x.index) <= m]

    def daily(x: pd.Series) -> pd.Series:
        return x.loc[pd.DatetimeIndex(x.index) <= end]

    return replace(
        inp,
        r_m=monthly(inp.r_m),
        r_d=inp.r_d.loc[pd.DatetimeIndex(inp.r_d.index) <= end],
        mkt_d=daily(inp.mkt_d),
        mkt_m=inp.mkt_m.loc[pd.PeriodIndex(inp.mkt_m.index) <= m],
        be_me=inp.be_me.loc[pd.PeriodIndex(inp.be_me.index).year <= m.year],
        size=monthly(inp.size),
        nfirms=monthly(inp.nfirms),
        x=daily(inp.x),
        macro=monthly(inp.macro),
    )


def last_complete(inp: Inputs) -> pd.Period:
    """The latest month m with French monthly and daily returns, FRED macro data, and an ECB
    rate on or after m's last US trading day, so every daily EUR return of m is defined
    (live_record.md §2, trigger rule)."""
    days = pd.DatetimeIndex(inp.r_d.index)
    m = min(
        pd.PeriodIndex(inp.r_m.index)[-1],
        days[-1].to_period("M"),
        pd.PeriodIndex(inp.macro.dropna(how="any").index)[-1],
    )
    last_us_day = days[days.to_period("M") <= m][-1]
    return m if pd.DatetimeIndex(inp.x.index)[-1] >= last_us_day else m - 1


def load(folder: Path) -> Inputs:
    """A vintage's inputs, after its manifest's hash check (snapshot.verify via load_inputs)."""
    return load_inputs(folder)
