"""Common target w* and the option A check (docs/math/policies.md §1, §7).

w*_t(gamma) = argmax_{w in simplex} mu_t'w - gamma/2 w' Sigma_t w, with mu_t the forecast made at
origin t (for month t+1) and Sigma_t the Ledoit-Wolf estimate on the 60 months ending at t
(inclusive; EUR from origin 2003-12, USD before: deviation D-007): both use information up to the
close of month t only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.policies.qp import QPResult, simplex_qp
from project.risk.covariance import ShrunkCov


def aligned(mu: pd.Series, assets: list[str], sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder (assets, sigma) to the forecast's index; every forecast asset must be present."""
    missing = set(mu.index) - set(assets)
    if missing:
        raise ValueError(f"no covariance for {sorted(missing)}")
    pos = [assets.index(a) for a in mu.index]
    return mu.to_numpy(dtype=float), sigma[np.ix_(pos, pos)]


def target_weights(mu: np.ndarray, sigma: np.ndarray, gamma: float) -> QPResult:
    """Lemma 1: unique for sigma > 0; invariant to adding a constant to mu."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return simplex_qp(gamma * sigma, mu, 1.0)


def l1(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b||_1, in [0, 2] for two points of the simplex."""
    return float(np.abs(a - b).sum())


@dataclass(frozen=True)
class OptionACheck:
    median_l1: float
    p90_l1: float
    turnover_usd: float  # mean of 1/2 ||w*_t - w*_{t-1}||_1: P1's target turnover, ignoring drift
    turnover_eur: float
    months: int
    keep_option_a: bool  # pre-specified rule (policies.md §7): median L1 <= threshold


def option_a_check(w_usd: np.ndarray, w_eur: np.ndarray, threshold: float = 0.25) -> OptionACheck:
    """Rows = consecutive origins, columns = assets (the same order in both arrays)."""
    if w_usd.shape != w_eur.shape or len(w_usd) < 2:
        raise ValueError("need two aligned (months, assets) arrays with at least 2 months")
    d = np.abs(w_usd - w_eur).sum(axis=1)

    def turnover(w: np.ndarray) -> float:
        return float(0.5 * np.abs(np.diff(w, axis=0)).sum(axis=1).mean())

    med = float(np.median(d))
    return OptionACheck(
        median_l1=med,
        p90_l1=float(np.quantile(d, 0.9)),
        turnover_usd=turnover(w_usd),
        turnover_eur=turnover(w_eur),
        months=len(d),
        keep_option_a=med <= threshold,
    )


EUR_FIRST = pd.Period("2003-12", "M")  # first origin with 60 EUR months (1999-01 .. 2003-12)


def policy_covariance(
    t: pd.Period,
    cov_usd: dict[pd.Period, tuple[list[str], ShrunkCov]],
    cov_eur: dict[pd.Period, tuple[list[str], ShrunkCov]],
    first_eur: pd.Period = EUR_FIRST,
) -> tuple[str, list[str], ShrunkCov]:
    """Deviation D-007 (policies.md §0): EUR window from ``first_eur`` on, USD before."""
    if t >= first_eur:
        if t not in cov_eur:
            raise ValueError(f"no EUR covariance for origin {t}")
        return ("EUR", *cov_eur[t])
    return ("USD", *cov_usd[t])
