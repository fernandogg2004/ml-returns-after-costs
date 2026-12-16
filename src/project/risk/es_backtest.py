"""Expected-shortfall forecasts and backtests (docs/math/tail_risk.md, Part A).

Sign convention: VaR and ES are positive loss amounts; X is the realized return.
  normal:  VaR = z_{1-a} sqrt(h),  ES = sqrt(h) phi(z_{1-a}) / a
  unit-variance t_nu (q = t_nu^{-1}(1-a)):
           VaR = s q sqrt(h),  ES = s g_nu(q)/a (nu + q^2)/(nu - 1) sqrt(h),  s = sqrt((nu-2)/nu)
Acerbi & Szekely (2014): I_t = 1{X_t < -VaR_t}, N = sum I_t,
  Z2 = sum X_t I_t / (T a ES_t) + 1 (E[Z2] = 0 under the forecast distribution: Proposition A2),
  Z1 = (1/N) sum X_t I_t / ES_t + 1 (N > 0).
p-values by simulating the forecast distributions (one-sided, small Z = risk underestimated).
FZ0 loss (Patton, Ziegel & Chen 2019) for v = -VaR < 0, e = -ES <= v:
  L = -1{x <= v}(v - x)/(a e) + v/e + ln(-e) - 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


def es_normal(h: np.ndarray, alpha: float) -> np.ndarray:
    z = stats.norm.ppf(1 - alpha)
    return np.asarray(np.sqrt(h) * stats.norm.pdf(z) / alpha, dtype=float)


def es_t(h: np.ndarray, alpha: float, nu: np.ndarray | float) -> np.ndarray:
    nu = np.asarray(nu, dtype=float)
    if np.any(nu <= 2):
        raise ValueError("unit-variance t needs nu > 2")
    q = stats.t.ppf(1 - alpha, nu)
    s = np.sqrt((nu - 2) / nu)
    return np.asarray(
        s * stats.t.pdf(q, nu) / alpha * (nu + q**2) / (nu - 1) * np.sqrt(h), dtype=float
    )


def var_t_level(h: np.ndarray, alpha: float, nu: np.ndarray | float) -> np.ndarray:
    """Vectorized over nu (risk/backtest.var_t takes a scalar nu)."""
    nu = np.asarray(nu, dtype=float)
    q = stats.t.ppf(1 - alpha, nu)
    return np.asarray(np.sqrt((nu - 2) / nu) * q * np.sqrt(h), dtype=float)


def z_stats(x: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> tuple[Any, Any, Any]:
    """(Z1, Z2, N) along the last axis (scalars for 1-D x); Z1 is NaN when N = 0."""
    hit = x < -var
    n = hit.sum(axis=-1)
    s = np.where(hit, x / es, 0.0)
    t = x.shape[-1]
    z2 = s.sum(axis=-1) / (t * alpha) + 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z1 = np.where(n > 0, s.sum(axis=-1) / np.maximum(n, 1) + 1.0, np.nan)
    return z1, z2, n


@dataclass(frozen=True)
class ESBacktest:
    T: int
    hits: int
    z1: float
    z2: float
    p_z1: float  # over simulated samples with N > 0
    p_z2: float
    draws: int


Nu = np.ndarray | float | None  # None: normal; else unit-variance t_nu (scalar or per period)


def simulate_returns(h: np.ndarray, nu: Nu, m: int, rng: np.random.Generator) -> np.ndarray:
    """(m, T) draws from the forecast distributions: sqrt(h_t) Z, Z normal or unit-variance t."""
    t = len(h)
    if nu is None:
        z = rng.standard_normal((m, t))
    else:
        nu_a = np.broadcast_to(np.asarray(nu, dtype=float), (t,))
        z = rng.standard_t(nu_a, size=(m, t)) * np.sqrt((nu_a - 2) / nu_a)
    return np.sqrt(h) * z


def es_backtest(
    x: np.ndarray, h: np.ndarray, alpha: float, nu: Nu = None,
    draws: int = 100_000, seed: int = 0, chunk: int = 10_000,
) -> ESBacktest:  # fmt: skip
    """A-S Z1, Z2 and simulated one-sided p-values (tail_risk.md A2). nu=None means normal."""
    x, h = np.asarray(x, dtype=float), np.asarray(h, dtype=float)
    if nu is None:
        var, es = stats.norm.ppf(1 - alpha) * np.sqrt(h), es_normal(h, alpha)
    else:
        var, es = var_t_level(h, alpha, nu), es_t(h, alpha, nu)
    z1, z2, n = z_stats(x, var, es, alpha)
    rng = np.random.default_rng(seed)
    le1 = valid1 = le2 = 0
    done = 0
    while done < draws:
        k = min(chunk, draws - done)
        s1, s2, sn = z_stats(simulate_returns(h, nu, k, rng), var, es, alpha)
        le2 += int((s2 <= z2).sum())
        if n > 0:
            ok = sn > 0
            valid1 += int(ok.sum())
            le1 += int((s1[ok] <= z1).sum())
        done += k
    p1 = le1 / valid1 if (n > 0 and valid1) else math.nan
    return ESBacktest(T=len(x), hits=int(n), z1=float(z1), z2=float(z2), p_z1=p1,
                      p_z2=le2 / draws, draws=draws)  # fmt: skip


def fz0_loss(v: np.ndarray, e: np.ndarray, x: np.ndarray, alpha: float) -> np.ndarray:
    """FZ0 loss; v = -VaR, e = -ES (both negative, e <= v)."""
    v, e, x = (np.asarray(a, dtype=float) for a in (v, e, x))
    if np.any(e >= 0):
        raise ValueError("FZ0 needs e < 0")
    return np.asarray(-((x <= v) * (v - x)) / (alpha * e) + v / e + np.log(-e) - 1.0, dtype=float)
