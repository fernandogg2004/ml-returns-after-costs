"""Inputs and targets of the deep volatility models (h3_deep_volatility.md §1, §4).

For industry i and origin month t (information: daily data through the last trading day of t):
  s2_{i,t}  = mean of eps_{i,d}^2 over the SCALE_DAYS trading days ending at t   (decimal^2/day)
  z_{i,d}   = eps_{i,d} / s_{i,t} for the last L trading days ending at t
  X_{i,t}   = [z, |z|], shape (L, 2), oldest first
  target    = RV_{i,t+1} (decimal^2/month), and n_{t+1} = trading days of month t+1 (a calendar
              fact), so a model output g maps to h_{i,t+1|t} = n_{t+1} s2_{i,t} exp(g).
Only rows with a complete window and a positive scale are kept. Nothing dated after the last
trading day of t enters X or s2 (V1); multiplying eps by c leaves X unchanged and multiplies
s2 by c^2, hence h by c^2 (V3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

L = 126  # input length, trading days (≈ 6 months)
SCALE_DAYS = 252  # scale window, trading days


@dataclass(frozen=True)
class Samples:
    origin: pd.PeriodIndex  # month t of each row
    industry: np.ndarray  # (N,) str
    x: np.ndarray  # (N, L, 2) float32
    s2: np.ndarray  # (N,) float64, daily variance scale at t
    n_next: np.ndarray  # (N,) trading days of t + 1 (NaN if unknown)
    rv_next: np.ndarray  # (N,) RV_{t+1} (NaN if not yet observed or too few days)

    def select(self, mask: np.ndarray) -> Samples:
        return Samples(self.origin[mask], self.industry[mask], self.x[mask], self.s2[mask],
                       self.n_next[mask], self.rv_next[mask])  # fmt: skip


def month_ends(index: pd.DatetimeIndex) -> dict[pd.Period, int]:
    """Position of the last trading day of each month in ``index``."""
    pos = pd.Series(np.arange(len(index)), index=index.to_period("M")).groupby(level=0).max()
    return {pd.Period(str(p), "M"): int(v) for p, v in pos.items()}


def month_sizes(index: pd.DatetimeIndex) -> dict[pd.Period, int]:
    """Number of trading days of each month in ``index``."""
    n = pd.Series(1, index=index.to_period("M")).groupby(level=0).size()
    return {pd.Period(str(p), "M"): int(v) for p, v in n.items()}


def build(eps: pd.DataFrame, rv: pd.DataFrame, origins: pd.PeriodIndex,
          length: int = L, scale_days: int = SCALE_DAYS) -> Samples:  # fmt: skip
    """Samples for every (origin, industry) with a complete window; eps: dates x industries."""
    idx = pd.DatetimeIndex(eps.index)
    ends = month_ends(idx)
    ndays = month_sizes(idx)
    vals = eps.to_numpy(dtype=float)
    need = max(length, scale_days)
    rows: list[tuple[pd.Period, str, np.ndarray, float, float, float]] = []
    for t in origins:
        if t not in ends or ends[t] + 1 < need:
            continue
        e = ends[t]
        win = vals[e + 1 - need : e + 1]  # need days ending at t, oldest first
        n_next = float(ndays.get(t + 1, np.nan))
        for j, name in enumerate(eps.columns):
            col = win[:, j]
            if np.isnan(col).any():
                continue
            s2 = float(np.mean(col[-scale_days:] ** 2))
            if not s2 > 0:
                continue
            z = col[-length:] / np.sqrt(s2)
            rv_next = float(rv[name].get(t + 1, np.nan))
            rows.append((t, str(name), np.stack([z, np.abs(z)], axis=1), s2, n_next, rv_next))
    if not rows:
        empty = np.empty(0)
        return Samples(pd.PeriodIndex([], freq="M"), empty.astype(str),
                       np.empty((0, length, 2), np.float32), empty, empty, empty)  # fmt: skip
    o, ind, x, s2, n, r = zip(*rows, strict=True)
    return Samples(pd.PeriodIndex(list(o), freq="M"), np.array(ind), np.stack(x).astype(np.float32),
                   np.array(s2), np.array(n), np.array(r))  # fmt: skip


def qlike(rv: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE L = RV/h - ln(RV/h) - 1 (risk_models.md §5); >= 0, = 0 iff h = RV."""
    q = rv / h
    out: np.ndarray = q - np.log(q) - 1.0
    return out


def qlike_excess(kappa: float) -> float:
    """f(kappa) = 1/(1+kappa) - 1 + ln(1+kappa): expected QLIKE cost of h = sigma^2 (1 + kappa)
    (h3_deep_volatility.md Proposition 1). f(0.2) = 0.0157 is the registered margin."""
    return 1.0 / (1.0 + kappa) - 1.0 + float(np.log1p(kappa))
