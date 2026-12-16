"""Market path: EUR price indices with TER drag on a synthetic path calendar (simulator.md §1-2).

A path is a list of source months (historical months, possibly repeated or resampled). Path month
k takes the trading days and daily EUR returns of its source month and is dated in calendar month
start + k, keeping each day's day-of-month (clamped to the month's length, so e.g. a source
31 January placed in a path February becomes 28/29 February; order within the month is kept).
Tax years and two-month windows are then measured on these path dates.

Price index:  P_{j,0^-} = 1,  P_{j,d} = P_{j,d-1} (1 + r_{j,d}) (1 - ter_j)^(1/252).
Plan day of month k: first trading day whose day-of-month >= plan_dom (frictions: 2, or 16).
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class MarketPath:
    assets: list[str]
    dates: pd.DatetimeIndex  # synthetic path date of each trading day (non-decreasing)
    month: np.ndarray  # path month index k of each trading day
    prices: np.ndarray  # (n_days, n_assets) EUR price index, TER-adjusted
    first_day: np.ndarray  # day index of the first trading day of each path month
    plan_day: np.ndarray  # day index of the plan day of each path month
    last_day: np.ndarray  # day index of the last trading day of each path month

    @property
    def n_months(self) -> int:
        return len(self.first_day)

    def price(self, day: int, asset: str) -> float:
        return float(self.prices[day, self.assets.index(asset)])


def build_path(
    daily_eur: pd.DataFrame,
    source_months: Sequence[pd.Period],
    ter: Mapping[str, float],
    plan_dom: int = 2,
    start: pd.Period = pd.Period("2000-01", "M"),  # noqa: B008 (immutable value object)
) -> MarketPath:
    """Assemble a path from daily EUR returns (rows: trading days, columns: assets)."""
    assets = [str(c) for c in daily_eur.columns]
    drag = np.array([(1.0 - ter[a]) ** (1.0 / TRADING_DAYS) for a in assets])
    src_month = pd.DatetimeIndex(daily_eur.index).to_period("M")
    rets: list[np.ndarray] = []
    dates: list[pd.Timestamp] = []
    months: list[int] = []
    first: list[int] = []
    plan: list[int] = []
    last: list[int] = []
    n = 0
    for k, src in enumerate(source_months):
        block = daily_eur.loc[src_month == src]
        if block.empty:
            raise ValueError(f"no trading days for source month {src}")
        if block.isna().any().any():
            raise ValueError(f"missing returns in source month {src}")
        target = start + k
        ndays = calendar.monthrange(target.year, target.month)[1]
        dom = np.minimum(pd.DatetimeIndex(block.index).day.to_numpy(), ndays)
        dates.extend(pd.Timestamp(target.year, target.month, int(d)) for d in dom)
        rets.append(block.to_numpy(dtype=float))
        months.extend([k] * len(block))
        first.append(n)
        on_or_after = np.flatnonzero(pd.DatetimeIndex(block.index).day.to_numpy() >= plan_dom)
        plan.append(n + int(on_or_after[0]) if len(on_or_after) else n + len(block) - 1)
        n += len(block)
        last.append(n - 1)
    gross = np.vstack(rets) + 1.0
    prices = np.cumprod(gross * drag, axis=0)
    return MarketPath(
        assets, pd.DatetimeIndex(dates), np.array(months), prices,
        np.array(first), np.array(plan), np.array(last),
    )  # fmt: skip
