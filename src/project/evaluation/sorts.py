"""Quintile portfolio sorts, monotonicity test and factor alpha (factor_research.md §4; D6).

- Quintiles: within month t, industries are ordered by (signal, industry code) so ties are
  broken deterministically, then bucket q = floor(5 k / N_t) + 1 for position k = 0..N_t-1
  (N_t = 49 gives sizes 10, 10, 10, 10, 9). Quintile return = equal-weighted mean of the
  members' next-month returns. Long-short = Q5 - Q1.
- MR test (Patton-Timmermann 2010): H0 min_j Δ_j <= 0 vs H1 min_j Δ_j > 0, Δ_j = μ_{j+1} - μ_j;
  statistic J = min_j Δ̂_j; p = P*(min_j(Δ̂*_j - Δ̂_j) >= J) under the stationary bootstrap.
- Alpha: OLS of the long-short return on factors with NW (HAC) standard errors.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from project.evaluation.bootstrap import hac_ols, stationary_indices
from project.evaluation.inference import nw_lag

N_Q = 5


def quintile_returns(panel: pd.DataFrame, signal: str, target: str) -> pd.DataFrame:
    """Months x [Q1..Q5] equal-weighted next-month returns."""
    df = panel[[signal, target]].dropna().reset_index()
    df = df.sort_values(["month", signal, "industry"], kind="mergesort")
    pos = df.groupby("month").cumcount()
    size = df.groupby("month")[signal].transform("size")
    df["q"] = (N_Q * pos // size) + 1
    out = df.pivot_table(index="month", columns="q", values=target, aggfunc="mean")
    out.columns = [f"Q{int(c)}" for c in out.columns]
    return out


def mr_test(
    q: pd.DataFrame, mean_block: float, n_boot: int = 999, seed: int = 0
) -> tuple[float, float]:
    """Return (J, p-value) for a strictly increasing pattern across the quintile means."""
    x = q[[f"Q{j}" for j in range(1, N_Q + 1)]].to_numpy(dtype=float)
    diffs = np.diff(x, axis=1)  # (T, 4): per-month Δ_j
    d_hat = diffs.mean(axis=0)
    j_stat = float(np.min(d_hat))
    idx = stationary_indices(len(diffs), mean_block, n_boot, np.random.default_rng(seed))
    d_star = diffs[idx].mean(axis=1)  # (n_boot, 4)
    j_star = (d_star - d_hat).min(axis=1)
    return j_stat, float((j_star >= j_stat).mean())


def factor_alpha(ls: pd.Series, factors: pd.DataFrame) -> dict[str, float]:
    """alpha, its NW standard error, t and two-sided normal p for ls_t = a + b'f_t + e_t."""
    data = pd.concat([ls.rename("ls"), factors], axis=1, join="inner").dropna()
    x = np.column_stack([np.ones(len(data)), data[factors.columns].to_numpy(dtype=float)])
    coef, se = hac_ols(data["ls"].to_numpy(dtype=float), x, nw_lag(len(data)))
    t = float(coef[0] / se[0])
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return {"alpha": float(coef[0]), "se": float(se[0]), "t": t, "p": p, "n": float(len(data))}
