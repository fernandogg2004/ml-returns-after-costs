"""Raw industry characteristics dated t (docs/math/data_layer.md §5).

Inputs are wide frames (rows = periods, columns = industries) of DECIMAL USD returns:
monthly frames have a PeriodIndex('M'), daily frames a DatetimeIndex. Every output row t
uses only data dated in month t or earlier (F_t-measurable); tests check this by truncation.
Features are computed from USD returns (Lemma A, §3). Rank normalization is a separate step.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

Ufunc = Callable[[np.ndarray], np.ndarray]


def _apply(f: Ufunc, df: pd.DataFrame) -> pd.DataFrame:
    """Elementwise numpy function that keeps the frame's labels (and its static type)."""
    return pd.DataFrame(f(df.to_numpy(dtype=float)), index=df.index, columns=df.columns)


def _consecutive(df: pd.DataFrame) -> pd.DataFrame:
    """Row shifts and rolling windows below count rows; they must be calendar months."""
    idx = pd.PeriodIndex(df.index)
    if len(idx) and not idx.equals(pd.period_range(idx[0], idx[-1], freq="M")):
        raise ValueError("monthly input must be indexed by consecutive months")
    return df


def momentum(r: pd.DataFrame) -> pd.DataFrame:
    """mom_t = prod_{s=t-11}^{t-1} (1 + r_s) - 1 (11 returns, skips month t); NaN if any missing."""
    log_gross = _apply(np.log1p, _consecutive(r)).shift(1)  # row t holds month t-1
    return _apply(np.expm1, log_gross.rolling(11, min_periods=11).sum())


def reversal(r: pd.DataFrame) -> pd.DataFrame:
    """rev_t = r_t (one-month reversal signal)."""
    return r.copy()


def _monthly_sq_and_count(r_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = pd.DatetimeIndex(r_daily.index).to_period("M")
    sq = _consecutive((r_daily**2).groupby(months).sum(min_count=1))
    return sq, r_daily.notna().groupby(months).sum()


def vol1(r_daily: pd.DataFrame, min_days: int = 15) -> pd.DataFrame:
    """Realized monthly volatility sqrt(sum_{d in t} r_d^2) (not annualized); NaN if < min_days."""
    sq, n = _monthly_sq_and_count(r_daily)
    return _apply(np.sqrt, sq).where(n >= min_days)


def vol12(r_daily: pd.DataFrame, min_days: int = 200) -> pd.DataFrame:
    """sqrt((21 / n) * sum of r_d^2 over months t-11..t): 12-month volatility in monthly units."""
    sq, n = _monthly_sq_and_count(r_daily)
    sq12 = sq.fillna(0.0).rolling(12, min_periods=12).sum()
    n12 = n.rolling(12, min_periods=12).sum()
    return _apply(np.sqrt, 21.0 * sq12 / n12).where(n12 >= min_days)


def beta(r: pd.DataFrame, r_mkt: pd.Series, window: int = 60, min_obs: int = 36) -> pd.DataFrame:
    """OLS slope of r_i on r_mkt (with intercept) over months t-59..t, via lstsq (no inverse)."""
    m = r_mkt.reindex(_consecutive(r).index).to_numpy()
    out = np.full(r.shape, np.nan)
    y_all = r.to_numpy()
    for t in range(len(r)):
        lo = max(0, t - window + 1)
        x, ys = m[lo : t + 1], y_all[lo : t + 1]
        for j in range(r.shape[1]):
            ok = ~np.isnan(x) & ~np.isnan(ys[:, j])
            if ok.sum() >= min_obs:
                design = np.column_stack([np.ones(ok.sum()), x[ok]])
                coef, *_ = np.linalg.lstsq(design, ys[ok, j], rcond=None)
                out[t, j] = coef[1]
    return pd.DataFrame(out, index=r.index, columns=r.columns)


def book_to_market(be_me_annual: pd.DataFrame, months: pd.PeriodIndex) -> pd.DataFrame:
    """sum BE / sum ME of formation year y, used July y → June y+1 (availability rule).

    The raw ratio, not its log (spec amendment §5): features are rank-normalized, so the log
    never changes a rank among positive values, while the raw ratio keeps negative aggregate
    book equity (e.g. Smoke since ~2015) as the lowest-ranked value instead of discarding it.
    """
    year = np.asarray(months.year) - (np.asarray(months.month) < 7)
    rows = be_me_annual.reindex(pd.PeriodIndex([pd.Period(str(y), "Y") for y in year]))
    rows.index = months
    return rows


def log_lagged(level: pd.DataFrame) -> pd.DataFrame:
    """log of a monthly level lagged one month (size, nfirms); non-positive → NaN.

    French codes a missing firm count as 0, which this maps to NaN.
    """
    level = _consecutive(level)
    return _apply(np.log, level.where(level > 0)).shift(1)
