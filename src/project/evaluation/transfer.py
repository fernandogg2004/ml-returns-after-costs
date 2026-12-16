"""Risk-adjusted transfer coefficient (docs/math/diagnostics.md §4; evaluation.md §8).

    TC = dw' alpha / ( ||Sigma^{1/2} dw|| ||Sigma^{-1/2} alpha|| ),   dw = w - b
computed with the Cholesky factor Sigma = L L' (Lemma 3): with x = L' dw and y = L^{-1} alpha
(a triangular solve, never an inverse), TC = x'y / (|x| |y|), since x'y = dw'alpha,
|x|^2 = dw' Sigma dw and |y|^2 = alpha' Sigma^{-1} alpha. |TC| <= 1 (Lemma 2, Cauchy-Schwarz).
TC is dimensionless: invariant to positive rescaling of dw, of alpha and of Sigma.

Inputs per bundle month m, all known at the decision (origin m - 1):
  alpha_m = mu_m - mean(mu_m)            demeaned M5 forecast (policies.md §1)
  b_m     cap weights n * s from the panel row of origin m - 1 (its size and nfirms are the
          lagged values the forecast itself used), or the long-only min-variance portfolio
  w_m     holdings after month m's executions at the plan-day close, over invested value
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from project.policies.target import target_weights
from project.simulator.engine import Account
from project.simulator.market import MarketPath


def transfer_coefficient(dw: np.ndarray, alpha: np.ndarray, sigma: np.ndarray) -> float:
    """Lemma 3; NaN when dw or alpha is zero (no active position or no forecast spread)."""
    chol = np.linalg.cholesky(sigma)  # raises unless Sigma is positive definite (Lemma 2)
    x = chol.T @ dw
    y = solve_triangular(chol, alpha, lower=True)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx <= 1e-12 or ny <= 1e-12:
        return float("nan")
    return float(x @ y / (nx * ny))


def cap_weights(panel: pd.DataFrame, origins: list[pd.Period], industries: list[str]) -> np.ndarray:
    """(n_origins, N) cap weights exp(size + nfirms), normalized; the panel stores both in logs."""
    want = [str(o) for o in origins]
    rows = panel[panel["month"].isin(want)]
    logcap = (rows.pivot(index="month", columns="industry", values="size")
              + rows.pivot(index="month", columns="industry", values="nfirms"))  # fmt: skip
    lc = logcap.reindex(index=want, columns=industries).to_numpy(dtype=float)
    if np.isnan(lc).any():
        raise ValueError("missing size or firm count for some origin and industry")
    cap = np.exp(lc - lc.max(axis=1, keepdims=True))  # common scale per row cancels below
    out: np.ndarray = cap / cap.sum(axis=1, keepdims=True)
    return out


def minvar_weights(sigma: np.ndarray) -> np.ndarray:
    """(n, N) long-only minimum-variance portfolio per month: the target with mu = 0."""
    n = sigma.shape[-1]
    return np.stack([target_weights(np.zeros(n), s, 1.0).x for s in sigma])


class WeightRecorder:
    """run_path `record` hook: invested weights and cash share at each month's plan-day close."""

    def __init__(self, industries: list[str]) -> None:
        self.industries = industries
        self.weights: list[np.ndarray] = []
        self.cash_share: list[float] = []

    def __call__(self, k: int, acct: Account, path: MarketPath) -> None:
        day = int(path.plan_day[k])
        v = np.array([acct.lots.holdings(a) * path.price(day, a) for a in self.industries])
        total = float(v.sum())
        self.weights.append(v / total if total > 0 else np.full(len(v), np.nan))
        self.cash_share.append(acct.cash / (total + acct.cash) if total + acct.cash > 0 else 1.0)


def monthly_tc(w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, b: np.ndarray) -> np.ndarray:
    """TC per month for weights w (n, N) against benchmark b (n, N); NaN where w is NaN."""
    alpha = mu - mu.mean(axis=1, keepdims=True)
    return np.array([np.nan if np.isnan(w[k]).any()
                     else transfer_coefficient(w[k] - b[k], alpha[k], sigma[k])
                     for k in range(len(w))])  # fmt: skip
