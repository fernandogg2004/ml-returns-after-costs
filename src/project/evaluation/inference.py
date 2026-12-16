"""Inference primitives for time series of monthly statistics (factor_research.md §1, §5).

- ``ic_series``: monthly Spearman rank IC (Pearson correlation of average ranks).
- ``newey_west_lrv``: Bartlett-kernel long-run variance, weights 1 - h/(L+1) (Newey-West 1987).
- ``hac_mean_test``: t-statistic for H0: E[x_t] = 0 with NW standard error (derivations D2).
- ``fixed_b_critical_value``: two-sided critical value of the fixed-b limit (Kiefer-Vogelsang
  2005), computed by simulation because the limit is pivotal; no tabulated constants are used.
- ``holm``: Holm (1979) step-down adjusted p-values (family-wise error control).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def nw_lag(t: int) -> int:
    """Pre-registered bandwidth L = floor(4 (T/100)^(2/9))."""
    return math.floor(4.0 * float((t / 100.0) ** (2.0 / 9.0)))


def ic_series(panel: pd.DataFrame, feature: str, target: str, min_obs: int = 3) -> pd.Series:
    """IC_t = corr(rank(feature_t), rank(target_{t+1})) over rows of month t with both present."""
    df = panel[[feature, target]].dropna()

    def one(g: pd.DataFrame) -> float:
        if len(g) < min_obs:
            return float("nan")
        ranks = g.rank(method="average")
        return float(np.corrcoef(ranks[feature], ranks[target])[0, 1])

    return df.groupby(level="month").apply(one).rename(f"ic_{feature}")


def flat_months(forecast: pd.Series, tol: float = 1e-12) -> pd.Series:
    """True for months where the forecast is constant across industries, up to rounding (D-014).

    A constant forecast ranks nothing. An exact test (sd == 0) misses months where floating-point
    rounding leaves differences near 1e-19, and ranks would then order the rounding errors.
    Forecasts are monthly returns (decimal), so tol = 1e-12 is far below any real difference."""
    return forecast.groupby(level="month").std() < tol


def newey_west_lrv(x: np.ndarray, lag: int) -> float:
    """sum_{|h|<=L} (1 - |h|/(L+1)) gamma_hat(h), with gamma_hat using divisor T (PSD estimate)."""
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("series contains NaN; drop missing months explicitly first")
    u = x - x.mean()
    t = len(u)
    lrv = float(u @ u) / t
    for h in range(1, lag + 1):
        lrv += 2.0 * (1.0 - h / (lag + 1.0)) * float(u[h:] @ u[:-h]) / t
    return lrv


def hac_mean_test(x: np.ndarray, lag: int | None = None) -> tuple[float, float, float, float]:
    """Return (mean, NW standard error, t, two-sided normal p-value) for H0: E[x] = 0."""
    x = np.asarray(x, dtype=float)
    t = len(x)
    if t < 3:
        raise ValueError(f"need at least 3 observations for a HAC test, got {t}")
    lag = nw_lag(t) if lag is None else lag
    se = math.sqrt(newey_west_lrv(x, lag) / t)
    stat = float(x.mean()) / se
    return float(x.mean()), se, stat, math.erfc(abs(stat) / math.sqrt(2.0))


def fixed_b_critical_value(
    b: float, alpha: float = 0.05, n_sim: int = 20_000, t_sim: int = 1_000, seed: int = 12345
) -> float:
    """Two-sided (1-alpha) critical value of the fixed-b limit of the NW t-statistic.

    Simulates t = sqrt(T) xbar / sqrt(NW(x; L)) for iid N(0,1) data of length t_sim with
    Bartlett bandwidth M = L+1 = b * t_sim. For our NW weights 1 - h/(L+1), b = (L+1)/T.
    """
    rng = np.random.default_rng(seed)
    lag = max(round(b * t_sim) - 1, 0)
    stats = np.empty(n_sim)
    for k in range(n_sim):
        x = rng.standard_normal(t_sim)
        stats[k] = math.sqrt(t_sim) * x.mean() / math.sqrt(newey_west_lrv(x, lag))
    return float(np.quantile(np.abs(stats), 1.0 - alpha))


def benjamini_yekutieli(pvalues: list[float]) -> list[float]:
    """BY (2001) q-values: FDR control under arbitrary dependence, c(m) = sum_{i<=m} 1/i."""
    m = len(pvalues)
    c = sum(1.0 / i for i in range(1, m + 1))
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    q = [0.0] * m
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k  # rank of p_i in ascending order
        running = min(running, pvalues[i] * m * c / rank)
        q[i] = min(running, 1.0)
    return q


def tost(
    x: np.ndarray, eps: float, lag: int | None = None, fixed_b: bool = False
) -> dict[str, float]:
    """Equivalence test of H0: |E[x]| >= eps vs H1: |E[x]| < eps (Schuirmann 1987), with the
    Newey-West standard error of ``hac_mean_test`` and normal quantiles.

    Two one-sided tests: p_lo for H0: E[x] <= -eps (stat (m + eps)/se, upper tail) and p_hi
    for H0: E[x] >= eps (stat (m - eps)/se, lower tail); p = max(p_lo, p_hi), a valid p-value
    for the composite null (h3_deep_volatility.md §2). Rejecting at alpha is the same as the
    (1 - 2 alpha) interval m +- z se lying inside (-eps, eps).
    fixed_b=True (robustness, pre-registration §6): the decision uses the fixed-b critical value
    of level 0.10 two-sided (= 0.05 one-sided, by symmetry of the limit) instead of 1.645; the
    reported p stays the normal one and ``equivalent_fixed_b`` carries the decision.
    """
    if eps <= 0:
        raise ValueError("the equivalence margin must be positive")
    t = len(np.asarray(x))
    lag = nw_lag(t) if lag is None else lag
    m, se, _, _ = hac_mean_test(x, lag)
    p_lo = 0.5 * math.erfc((m + eps) / se / math.sqrt(2.0))
    p_hi = 0.5 * math.erfc((eps - m) / se / math.sqrt(2.0))
    z90 = 1.6448536269514722  # Phi^{-1}(0.95)
    out = {"mean": m, "se": se, "p": max(p_lo, p_hi), "lo90": m - z90 * se,
           "hi90": m + z90 * se}  # fmt: skip
    if fixed_b:
        c = fixed_b_critical_value((lag + 1) / t, alpha=0.10)
        out["equivalent_fixed_b"] = float(m - c * se > -eps and m + c * se < eps)
    return out


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
