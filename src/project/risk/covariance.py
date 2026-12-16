"""Ledoit-Wolf shrinkage to the scaled identity, conditioning reports, rolling estimates.

Ledoit & Wolf (2004, JMVA), derivations D-LW, with <A,B> = tr(A B')/p and ||A||^2 = <A,A>:
  S = X'X/n (X demeaned by the sample mean: an approximation, LW assume known zero means)
  m = <S, I>,  d^2 = ||S - m I||^2,  bbar^2 = (1/n^2) sum_k ||x_k x_k' - S||^2,
  b^2 = min(bbar^2, d^2),  delta = b^2 / d^2,  Sigma_hat = delta m I + (1 - delta) S.
Using ||x x' - S||_F^2 = ||x||^4 - 2 x'Sx + ||S||_F^2, bbar^2 needs no p x p matrix per row.
No inverse of Sigma_hat is formed: the minimum-variance diagnostic uses a Cholesky solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ShrunkCov:
    sigma: np.ndarray
    delta: float  # shrinkage intensity in [0, 1]
    eig_min: float
    eig_max: float
    condition: float  # eig_max / eig_min (2-norm condition number of a symmetric PD matrix)


def ledoit_wolf(x: np.ndarray) -> ShrunkCov:
    """Shrinkage estimate from an (n, p) matrix of observations (rows = periods)."""
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("observations contain NaN; select complete assets first")
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    m = float(np.trace(s)) / p
    d2 = float(np.sum((s - m * np.eye(p)) ** 2)) / p
    sq_norm = np.einsum("ij,ij->i", xc, xc)  # ||x_k||^2
    quad = np.einsum("ij,jk,ik->i", xc, s, xc)  # x_k' S x_k
    bbar2 = float(np.sum(sq_norm**2 - 2 * quad + np.sum(s**2))) / p / n**2
    b2 = min(bbar2, d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    sigma = delta * m * np.eye(p) + (1 - delta) * s
    eig = np.linalg.eigvalsh(sigma)
    return ShrunkCov(sigma, delta, float(eig[0]), float(eig[-1]), float(eig[-1] / eig[0]))


def gmv_weights(sigma: np.ndarray) -> np.ndarray:
    """Global minimum-variance weights Sigma^{-1} 1 / (1' Sigma^{-1} 1), via Cholesky solves."""
    c = np.linalg.cholesky(sigma)
    y = np.linalg.solve(c.T, np.linalg.solve(c, np.ones(len(sigma))))
    return np.asarray(y / y.sum(), dtype=float)


def rolling_ledoit_wolf(
    r_monthly: pd.DataFrame, window: int = 60
) -> dict[pd.Period, tuple[list[str], ShrunkCov]]:
    """For each month t, LW on months t-window+1..t over assets complete in that window."""
    idx = pd.PeriodIndex(r_monthly.index)
    if len(idx) and not idx.equals(pd.period_range(idx[0], idx[-1], freq="M")):
        raise ValueError("monthly returns must be indexed by consecutive months")
    out: dict[pd.Period, tuple[list[str], ShrunkCov]] = {}
    for k in range(window - 1, len(r_monthly)):
        block = r_monthly.iloc[k - window + 1 : k + 1]
        assets = [str(c) for c in block.columns[block.notna().all()]]
        if len(assets) >= 2:
            out[idx[k]] = (assets, ledoit_wolf(block[assets].to_numpy()))
    return out
