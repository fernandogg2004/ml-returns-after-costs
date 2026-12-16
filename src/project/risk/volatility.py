"""Realized variance, EWMA and monthly HAR-RV (risk_models.md §2).

Units: daily returns are decimals; variances are decimal^2 per day (EWMA state) or per month
(RV, forecasts). Every forecast dated t uses data up to the end of month t only.

- Realized variance: RV_t = sum_{d in t} eps_d^2, eps_d = r_d - mean of the previous 252
  trading days (trailing, so no future data; the daily mean is negligible but removed).
- EWMA: sigma^2_{d+1} = lam sigma^2_d + (1 - lam) eps_d^2, lam = 0.94 (fixed); monthly forecast
  n_{t+1} sigma^2_{d+1} (flat term structure).
- HAR-RV (monthly): RV_{t+1} = b0 + b1 RV_t + b2 mean(RV_{t-2..t}) + b3 mean(RV_{t-11..t}) + u,
  OLS (lstsq) on the last ``window`` complete (regressor, target) pairs, refitted every month;
  fitted values below ``floor`` are set to ``floor`` and counted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA = 0.94


def trailing_demeaned(r_daily: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """eps_d = r_d - mean(r_{d-window..d-1}); NaN until ``window`` past days exist."""
    past_mean = r_daily.rolling(window, min_periods=window).mean().shift(1)
    return r_daily - past_mean


def realized_variance(eps: pd.DataFrame, min_days: int = 15) -> pd.DataFrame:
    """Monthly RV_t = sum of squared daily eps in month t (NaN if fewer than ``min_days``)."""
    months = pd.DatetimeIndex(eps.index).to_period("M")
    rv = (eps**2).groupby(months).sum(min_count=1)
    n = eps.notna().groupby(months).sum()
    return rv.where(n >= min_days)


def ewma_month_end(eps: pd.Series, lam: float = LAMBDA, init_days: int = 60) -> pd.Series:
    """Daily EWMA variance; returns sigma^2_{d+1} at each month's last day (index: month)."""
    x = eps.dropna()
    s2 = float(np.mean(x.iloc[:init_days] ** 2))  # initial level from the first days
    out = np.empty(len(x))
    vals = x.to_numpy()
    for d in range(len(vals)):
        s2 = lam * s2 + (1 - lam) * vals[d] ** 2  # becomes sigma^2_{d+1}
        out[d] = s2
    ser = pd.Series(out, index=x.index)
    return ser.groupby(pd.DatetimeIndex(ser.index).to_period("M")).last()


def har_design(rv: pd.Series) -> pd.DataFrame:
    """Regressors dated t: RV_t, 3-month mean, 12-month mean (consecutive months required)."""
    idx = pd.PeriodIndex(rv.index)
    if len(idx) and not idx.equals(pd.period_range(idx[0], idx[-1], freq="M")):
        raise ValueError("RV series must be indexed by consecutive months")
    return pd.DataFrame(
        {
            "rv1": rv,
            "rv3": rv.rolling(3, min_periods=3).mean(),
            "rv12": rv.rolling(12, min_periods=12).mean(),
        }
    )


def har_forecasts(rv: pd.Series, window: int = 120, floor: float = 1e-6) -> tuple[pd.Series, int]:
    """Forecast of RV_{t+1} made at each month t; returns (forecasts, number of floored values)."""
    x = har_design(rv)
    y_next = rv.shift(-1)
    out = pd.Series(np.nan, index=rv.index, name="har")
    floored = 0
    for k in range(len(rv)):
        # pairs (x_s, RV_{s+1}) with s+1 <= t, i.e. s <= t-1: only data known at t
        lo = max(0, k - window)
        xs, ys = x.iloc[lo:k], y_next.iloc[lo:k]
        ok = xs.notna().all(axis=1) & ys.notna()
        if ok.sum() < window or x.iloc[k].isna().any():
            continue
        design = np.column_stack([np.ones(int(ok.sum())), xs[ok].to_numpy()])
        coef, *_ = np.linalg.lstsq(design, ys[ok].to_numpy(), rcond=None)
        f = float(coef[0] + x.iloc[k].to_numpy() @ coef[1:])
        if f < floor:
            f, floored = floor, floored + 1
        out.iloc[k] = f
    return out, floored
