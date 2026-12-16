"""Automatic expected block length for the stationary bootstrap (docs/math/evaluation.md §4).

Politis & White (2004), with the correction of Patton, Politis & White (2009, Econometric
Reviews 28(4), 372-375): D_SB = 2 g(0)^2 (item 1 of the correction, verified from the paper).
    b_opt,SB = (2 G^2 / D_SB)^{1/3} N^{1/3},  G = sum_k |k| gamma(k),  g(0) = sum_k gamma(k).
Check: AR(1) with rho = 0.7, N = 200 gives 11.47, the paper's Table 1 (see the tests).

Estimator, transcribed from the authors' reference code (A. Patton, opt_block_length_REV_dec07,
public.econ.duke.edu/~ap172/code.html, fetched 2026-11-20):
  1. sample autocorrelations rho(1..m_max) on the common sample, m_max = ceil(sqrt n) + K_N;
  2. m_hat = first lag j such that |rho(j)|, ..., |rho(j+K_N-1)| are all < c sqrt(log10(n)/n)
     (if no such run: the largest significant lag); M = min(2 m_hat, m_max);
  3. flat-top window lam(t) = 1 (|t| < 1/2), 2(1 - |t|) (1/2 <= |t| <= 1), 0 otherwise;
     G = sum_{|k|<=M} lam(k/M) |k| acv(k),  D_SB = 2 (sum_{|k|<=M} lam(k/M) acv(k))^2;
  4. b = (2 G^2 / D_SB)^{1/3} n^{1/3}, capped at b_max = ceil(min(3 sqrt n, n/3)); b = 1 if M = 0.
Defaults K_N = max(5, sqrt(log10 n)) and c = 2 follow that code. The R package np (b.star) uses
K_N = ceil(log10 n) and c = qnorm(0.975): an ambiguity reported as a sensitivity, not resolved.
"""

from __future__ import annotations

import math

import numpy as np


def theoretical_block(G: float, g0: float, n: int) -> float:
    """b_opt,SB from the true G and g(0) (equations (6)-(7) of PW 2004 with D_SB = 2 g(0)^2)."""
    return float((2 * G**2 / (2 * g0**2)) ** (1 / 3) * n ** (1 / 3))


def _lam(t: np.ndarray) -> np.ndarray:
    a = np.abs(t)
    return np.where(a < 0.5, 1.0, np.where(a <= 1.0, 2 * (1 - a), 0.0))


def block_length(x: np.ndarray, kn: float | None = None, c: float = 2.0) -> float:
    x = np.asarray(x, dtype=float)
    n = x.size
    if x.ndim != 1 or n < 10 or np.isnan(x).any():
        raise ValueError("need a 1-d series without NaN, length >= 10")
    kn_ = max(5.0, math.sqrt(math.log10(n))) if kn is None else kn
    k = math.ceil(kn_)
    mmax = math.ceil(math.sqrt(n) + kn_)
    bmax = math.ceil(min(3 * math.sqrt(n), n / 3))
    base = x[mmax:]
    rho = np.array([np.corrcoef(base, x[mmax - j : n - j])[0, 1] for j in range(1, mmax + 1)])
    crit = c * math.sqrt(math.log10(n) / n)
    small = np.abs(rho) < crit
    runs = [j for j in range(1, mmax - k + 2) if small[j - 1 : j - 1 + k].all()]
    if runs:
        mhat = runs[0]
    else:
        sig = np.flatnonzero(~small)
        mhat = int(sig[-1]) + 1 if sig.size else 0
    M = min(2 * mhat, mmax)
    if M == 0:
        return 1.0
    lags = np.arange(-M, M + 1)
    base = x[M:]
    acv0 = np.array([np.cov(base, x[M - j : n - j])[0, 1] for j in range(1, M + 1)])
    acv = np.concatenate([acv0[::-1], [np.var(base, ddof=1)], acv0])
    w = _lam(lags / M)
    G = float((w * np.abs(lags) * acv).sum())
    dsb = 2 * float((w * acv).sum()) ** 2
    b = (2 * G**2 / dsb) ** (1 / 3) * n ** (1 / 3) if dsb > 0 else float(bmax)
    return float(min(b, bmax))
