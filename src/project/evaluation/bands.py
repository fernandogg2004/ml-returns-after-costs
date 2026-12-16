"""Simultaneous sup-t bands, break-even sets and crossing counts (docs/math/evaluation.md §5).

Montiel Olea & Plagborg-Moller (2019): for an estimate Delta(C) on a grid and bootstrap
replicates Delta*_b(C),
    se(C) = sd_b Delta*_b(C),   c = q_{1-alpha}( max_C |Delta*_b(C) - Delta(C)| / se(C) ),
    band  = Delta(C) +- c se(C).
Quantiles use numpy's "higher" method (an order statistic, never interpolated), so the empirical
inequalities pointwise <= sup-t <= Bonferroni hold exactly, not only asymptotically:
  - max_C t_b(C) >= t_b(C) for every C, so its quantile is at least each pointwise quantile;
  - #{b: max_C t_b > c} <= sum_C #{b: t_b(C) > c} <= G * alpha/G * B when c is the largest
    pointwise (1 - alpha/G) order statistic.
Grid points with se = 0 (e.g. two policies that coincide there) are excluded from the max and
reported; their band is the point estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Band:
    estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    se: np.ndarray
    crit: float  # sup-t critical value
    excluded: np.ndarray  # bool: grid points with se = 0


def _t(est: np.ndarray, reps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    est, reps = np.asarray(est, float), np.asarray(reps, float)
    if reps.ndim != 2 or reps.shape[1] != est.size or reps.shape[0] < 2:
        raise ValueError("replicates must be (B >= 2, G) with G = len(estimate)")
    se = reps.std(axis=0, ddof=1)
    ok = se > 0
    t = np.abs(reps[:, ok] - est[ok]) / se[ok]
    return se, ok, t


def sup_t_band(est: np.ndarray, reps: np.ndarray, alpha: float) -> Band:
    se, ok, t = _t(est, reps)
    crit = float(np.quantile(t.max(axis=1), 1 - alpha, method="higher")) if ok.any() else 0.0
    half = np.where(ok, crit * se, 0.0)
    return Band(np.asarray(est, float), est - half, est + half, se, crit, ~ok)


def pointwise_crit(est: np.ndarray, reps: np.ndarray, alpha: float) -> np.ndarray:
    """Per-point (1 - alpha) order statistic of |t|; NaN where se = 0."""
    se, ok, t = _t(est, reps)
    out = np.full(se.size, np.nan)
    out[ok] = np.quantile(t, 1 - alpha, axis=0, method="higher")
    return out


def breakeven_sets(band: Band) -> tuple[np.ndarray, np.ndarray]:
    """Inner {lower >= 0} and outer {upper >= 0} sets on the grid (inner within B within outer)."""
    return band.lower >= 0, band.upper >= 0


def sign_changes(reps: np.ndarray) -> np.ndarray:
    """Sign changes of each replicate along the grid; exact zeros carry the last nonzero sign."""
    out = np.zeros(len(reps), dtype=int)
    for b, row in enumerate(np.sign(np.asarray(reps, float))):
        nz = row[row != 0]
        out[b] = int((nz[1:] != nz[:-1]).sum())
    return out


def crossing_shares(reps: np.ndarray) -> dict[str, float]:
    """Share of replicates with 0, 1 or >= 2 sign changes (not a posterior probability)."""
    n = sign_changes(reps)
    return {"0": float((n == 0).mean()), "1": float((n == 1).mean()), ">=2": float((n >= 2).mean())}
