"""Time- and money-weighted returns, drawdown, information ratio (docs/math/diagnostics.md §2-§3).

Month k = 0..H-1: V_k is the mark-to-mid value at the close of month k, f_k the flow credited to
cash at the start of month k (C0 + a at k = 0, then a), before any trade.
    TWR    r_k = V_k / (V_{k-1} + f_k) - 1,  V_{-1} = 0                    (Lemma 1: exact here)
           R_TW = prod_k (1 + r_k)^{12/H} - 1                              (annualized)
    MWR    the rho > -1 solving  g(rho) = sum_k f_k (1+rho)^{(H-k)/12} - W_T = 0
           (Proposition 2: unique if f >= 0, some f > 0, W_T > 0)
    MDD    max_k 1 - I_k / max_{j<=k} I_j  on the TWR index I_k = prod_{j<=k} (1 + r_j)
    IR     sqrt(12) mean(d) / sd(d),  d_k = r^A_k - r^B_k
Taxes and forced sales are costs inside a month, not flows, so they lower r_k (§2).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def twr_returns(values: np.ndarray, flows: np.ndarray) -> np.ndarray:
    """Monthly r_k; pass W_T as the last value for the after-liquidation version (§2)."""
    v, f = np.asarray(values, dtype=float), np.asarray(flows, dtype=float)
    if v.ndim != 1 or v.shape != f.shape or v.size == 0:
        raise ValueError("values and flows must be 1-d arrays of the same non-zero length")
    start = np.concatenate([[0.0], v[:-1]]) + f  # money at work at the start of each month
    if (start <= 0).any():
        raise ValueError("no money at work in some month: its return is undefined")
    out: np.ndarray = v / start - 1.0
    return out


def annualized(r: np.ndarray) -> float:
    """R = prod(1 + r)^{12/H} - 1, through logs; -1 if any month lost everything."""
    g = 1.0 + np.asarray(r, dtype=float)
    if (g <= 0).any():
        return -1.0
    return float(np.expm1(12.0 * np.log(g).sum() / g.size))


def mwr(flows: np.ndarray, terminal: float) -> float:
    """Annualized money-weighted return (Proposition 2); NaN when W_T <= 0 (no root, §2).
    Near rho = -1 (a large loss annualized over a short time) 1 + rho keeps few significant
    digits; mwr_log is then the accurate quantity."""
    return float(np.expm1(mwr_log(flows, terminal)))


def mwr_log(flows: np.ndarray, terminal: float) -> float:
    """log(1 + rho) of the MWR, the variable the root is solved in; NaN when W_T <= 0."""
    f = np.asarray(flows, dtype=float)
    if f.ndim != 1 or (f < 0).any() or not (f > 0).any():
        raise ValueError("Proposition 2 needs non-negative flows, at least one positive")
    if terminal <= 0:
        return float("nan")
    expo = (f.size - np.arange(f.size)) / 12.0  # years from the flow to the end of month H-1

    def g(logx: float) -> float:  # in log(1 + rho): strictly increasing, no overflow below 700
        return float(np.sum(f * np.exp(expo * logx)) - terminal)

    lo, hi = -1.0, 1.0
    while g(lo) >= 0:  # g -> -W_T < 0 as log x -> -inf (proof of Proposition 2)
        lo *= 2.0
    while g(hi) <= 0:  # g -> +inf as log x -> +inf
        hi *= 2.0
    return float(brentq(g, lo, hi, xtol=1e-14, rtol=1e-12))


def max_drawdown(r: np.ndarray) -> float:
    """Largest peak-to-trough fall of the TWR index, in [0, 1]; the start counts as a peak."""
    index = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], index]))[1:]
    return float(np.max(1.0 - index / peak))


def information_ratio(ra: np.ndarray, rb: np.ndarray) -> float:
    """Annualized IR of A against B on the same months; NaN if the active return is constant."""
    d = np.asarray(ra, dtype=float) - np.asarray(rb, dtype=float)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("need two aligned 1-d return series of length >= 2")
    sd = d.std(ddof=1)
    return float(np.sqrt(12.0) * d.mean() / sd) if sd > 0 else float("nan")
