"""USD → EUR return conversion (docs/math/data_layer.md §3).

Notation: S_d = USD per 1 EUR (ECB reference rate); X_d = 1/S_d = EUR per 1 USD.

  monthly  r^EUR_t = (1 + r^USD_t) · X_t / X_{t-1} − 1,  X_t = X_d at the last US trading day
           of month t (so monthly and compounded daily EUR returns telescope exactly)
  daily    r^EUR_d = (1 + r^USD_d) · X_d / X_{d⁻} − 1,   d⁻ = previous US trading day,
           X_d = last ECB fixing on or before d (forward fill)

Units: returns are dimensionless decimals; X is EUR/USD, so X_t/X_{t-1} is dimensionless.
The ECB fixes at ~14:15 CET, before the US close: the resulting timing mismatch is an
approximation documented in §3 and diagnosed, not corrected.
"""

from __future__ import annotations

import pandas as pd


def from_percent(df: pd.DataFrame) -> pd.DataFrame:
    """French returns are published in percent; convert to decimals."""
    return df / 100.0


def eur_per_usd(usd_per_eur: pd.Series) -> pd.Series:
    """X = 1/S. Input must be strictly positive (guaranteed by the ECB parser)."""
    return (1.0 / usd_per_eur).rename("eur_per_usd")


def monthly_fx(x_daily: pd.Series, us_days: pd.DatetimeIndex) -> pd.Series:
    """X_t = X_d at the last US trading day d of month t (PeriodIndex 'M').

    An ECB fixing dated after the month's last US trading day (e.g. 31 May on Memorial
    Day) belongs to the next month's FX move, consistently with the daily convention.
    """
    x_us = daily_x_on_us_days(x_daily, us_days)
    return x_us.groupby(us_days.to_period("M")).last()


def _require_consecutive(index: pd.PeriodIndex) -> None:
    full = pd.period_range(index[0], index[-1], freq="M")
    if len(index) != len(full) or not (index == full).all():
        raise ValueError("monthly returns must be indexed by consecutive months")


def monthly_eur_returns(r_usd: pd.DataFrame, x_monthly: pd.Series) -> pd.DataFrame:
    """Monthly EUR returns; NaN where X_t or X_{t-1} is unavailable (before 1999-02)."""
    index = pd.PeriodIndex(r_usd.index)
    _require_consecutive(index)
    x = x_monthly.reindex(index)
    growth = x / x.shift(1)
    return (1.0 + r_usd).mul(growth, axis=0) - 1.0


def daily_x_on_us_days(
    x_daily: pd.Series, us_days: pd.DatetimeIndex, max_stale_days: int = 7
) -> pd.Series:
    """X_d for each US trading day d: last ECB fixing on or before d.

    Raises if a forward-filled value is older than ``max_stale_days`` calendar days
    (after the first fixing), which would signal a gap in the FX data.
    """
    fix_dates = pd.Series(x_daily.index, index=x_daily.index)
    union = x_daily.index.union(us_days)
    x = x_daily.reindex(union).ffill().reindex(us_days)
    last_fix = fix_dates.reindex(union).ffill().reindex(us_days)
    stale = (us_days - pd.DatetimeIndex(last_fix)).days
    if (stale[last_fix.notna().to_numpy()] > max_stale_days).any():
        raise ValueError(f"ECB fixing older than {max_stale_days} days on a US trading day")
    return x


def daily_eur_returns(r_usd: pd.DataFrame, x_daily: pd.Series) -> pd.DataFrame:
    """Daily EUR returns on US trading days (rows of ``r_usd``); NaN before the first fixing."""
    us_days = pd.DatetimeIndex(r_usd.index)
    x = daily_x_on_us_days(x_daily, us_days)
    growth = x / x.shift(1)
    return (1.0 + r_usd).mul(growth, axis=0) - 1.0
