"""Probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV;
Bailey, Borwein, Lopez de Prado & Zhu 2017, §3), docs/math/data_snooping.md §2.

x is a (T, N) array of per-period log gross returns log(1 + r) of N configurations. A subset of
months J is scored by the CE-consistent growth rate (§2.2, an approximation for CRRA(gamma)):
    g_n(J) = mean_J x_n - (gamma - 1)/2 var_J x_n      (var with divisor |J|).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class PboResult:
    pbo: float  # share of splits with lambda <= 0
    lam: np.ndarray  # (C,) logits of the OOS relative rank of the IS winner
    g_is: np.ndarray  # (C,) IS score of the IS winner
    g_oos: np.ndarray  # (C,) OOS score of the same configuration
    slope: float  # OLS slope of g_oos on g_is (performance degradation, BBLZ §4)
    p_oos_loss: float  # share of splits where the IS winner has g_oos < 0
    n_splits: int


def growth(x: np.ndarray, gamma: float) -> np.ndarray:
    """g over all rows of x, per column (the §2.2 score on a full sample)."""
    out: np.ndarray = x.mean(axis=0) - 0.5 * (gamma - 1.0) * x.var(axis=0)
    return out


@cache
def splits(s: int) -> np.ndarray:
    """(C(s, s/2), s) boolean matrix: row c marks the blocks in-sample for split c (cached and
    read-only: the same object is shared by every call)."""
    if s % 2:
        raise ValueError("S must be even")
    rows = [np.isin(np.arange(s), c) for c in combinations(range(s), s // 2)]
    out = np.array(rows)
    out.flags.writeable = False
    return out


def pbo(x: np.ndarray, gamma: float = 5.0, s: int = 16) -> PboResult:
    """CSCV with s contiguous blocks (np.array_split: sizes differ by at most one month).

    Per split: n* = argmax_n g_n(IS); omega = rank of g_n*(OOS) among the N OOS scores
    (1 = worst) / (N + 1); lambda = log(omega / (1 - omega)); PBO = share of lambda <= 0."""
    t, n = x.shape
    if n < 2:
        raise ValueError("need at least two configurations")
    blocks = np.array_split(np.arange(t), s)
    cnt = np.array([len(b) for b in blocks], dtype=float)  # (s,)
    s1 = np.array([x[b].sum(axis=0) for b in blocks])  # (s, N) block sums
    s2 = np.array([(x[b] ** 2).sum(axis=0) for b in blocks])  # (s, N) block sums of squares
    m = splits(s).astype(float)  # (C, s)

    def score(mask: np.ndarray) -> np.ndarray:
        k = mask @ cnt  # (C,) months in the subset
        mean = (mask @ s1) / k[:, None]
        var = (mask @ s2) / k[:, None] - mean**2
        out: np.ndarray = mean - 0.5 * (gamma - 1.0) * var
        return out  # (C, N)

    g_in, g_out = score(m), score(1.0 - m)
    best = g_in.argmax(axis=1)
    rows = np.arange(len(best))
    g_oos = g_out[rows, best]
    rank = (g_out < g_oos[:, None]).sum(axis=1) + 1  # 1 = worst; ties have probability 0
    omega = rank / (n + 1)
    lam = np.log(omega / (1.0 - omega))
    g_is = g_in[rows, best]
    var_is = float(np.var(g_is))  # slope undefined (nan) when every IS winner scores the same
    slope = (
        float(np.mean((g_is - g_is.mean()) * (g_oos - g_oos.mean())) / var_is)
        if var_is > 0
        else float("nan")
    )
    return PboResult(float(np.mean(lam <= 0)), lam, g_is, g_oos, slope,
                     float(np.mean(g_oos < 0)), len(best))  # fmt: skip
