"""GARCH(1,1): filter, Gaussian QMLE / Student-t MLE, sandwich SEs, monthly forecast.

Model (risk_models.md §2; derivations D-G1..D-G3):
  eps_d = sigma_d z_d,  sigma_d^2 = omega + alpha eps_{d-1}^2 + beta sigma_{d-1}^2,
  omega > 0, alpha, beta >= 0, alpha + beta < 1 (covariance stationarity, needed by D-G3).
Reparameterization for unconstrained optimization:
  omega = exp(t0), s = logistic(t1) = alpha + beta in (0,1), c = logistic(t2): alpha = s c,
  beta = s (1 - c); for the t distribution nu = 2 + exp(t3) > 2.
Initialization: sigma_0^2 = sample variance of eps (a standard choice; its effect vanishes
geometrically at rate alpha + beta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special


@dataclass(frozen=True)
class GarchFit:
    omega: float
    alpha: float
    beta: float
    nu: float  # inf for the Gaussian QMLE
    loglik: float
    converged: bool
    se: np.ndarray  # sandwich (QMLE) SEs of (omega, alpha, beta); NaN if unavailable

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def filter_sigma2(eps: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """sigma_d^2 for d = 0..n (the last entry is the one-step-ahead forecast)."""
    s2 = np.empty(len(eps) + 1)
    s2[0] = float(np.var(eps))
    for d in range(len(eps)):
        s2[d + 1] = omega + alpha * eps[d] ** 2 + beta * s2[d]
    return s2


def _natural(theta: np.ndarray) -> tuple[float, float, float, float]:
    s, c = special.expit(theta[1]), special.expit(theta[2])
    nu = 2.0 + math.exp(theta[3]) if len(theta) > 3 else math.inf
    return math.exp(theta[0]), float(s * c), float(s * (1 - c)), nu


def loglik_terms(eps: np.ndarray, omega: float, alpha: float, beta: float, nu: float) -> np.ndarray:
    """Per-observation log-likelihood (Gaussian if nu is inf, else standardized t)."""
    s2 = filter_sigma2(eps, omega, alpha, beta)[:-1]
    if math.isinf(nu):
        return np.asarray(-0.5 * (math.log(2 * math.pi) + np.log(s2) + eps**2 / s2), dtype=float)
    if not nu > 2.0:  # outside the parameter space (e.g. exp underflow in nu = 2 + exp(t3))
        return np.full(len(eps), -np.inf)
    const = (
        special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    )
    terms = const - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(eps**2 / ((nu - 2) * s2))
    return np.asarray(terms, dtype=float)


def _sandwich_se(eps: np.ndarray, params: np.ndarray, nu: float) -> np.ndarray:
    """J^{-1} I J^{-1} / n with numerical derivatives in (omega, alpha, beta); nu held fixed."""
    n, k = len(eps), 3
    h = np.maximum(np.abs(params) * 1e-4, 1e-10)
    scores = np.empty((n, k))
    for j in range(k):
        up, dn = params.copy(), params.copy()
        up[j] += h[j]
        dn[j] -= h[j]
        scores[:, j] = (
            loglik_terms(eps, up[0], up[1], up[2], nu) - loglik_terms(eps, dn[0], dn[1], dn[2], nu)
        ) / (2 * h[j])
    hess = np.empty((k, k))
    for j in range(k):
        up, dn = params.copy(), params.copy()
        up[j] += h[j]
        dn[j] -= h[j]
        g_up = _total_grad(eps, up, nu, h)
        g_dn = _total_grad(eps, dn, nu, h)
        hess[:, j] = (g_up - g_dn) / (2 * h[j])
    j_mat = -(hess + hess.T) / 2 / n
    i_mat = scores.T @ scores / n
    try:
        a = np.linalg.solve(j_mat, i_mat)
        v = np.linalg.solve(j_mat, a.T).T / n  # J^{-1} I J^{-1} / n without forming J^{-1}
        return np.sqrt(np.clip(np.diag(v), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def _total_grad(eps: np.ndarray, p: np.ndarray, nu: float, h: np.ndarray) -> np.ndarray:
    g = np.empty(3)
    for j in range(3):
        up, dn = p.copy(), p.copy()
        up[j] += h[j]
        dn[j] -= h[j]
        g[j] = (
            loglik_terms(eps, up[0], up[1], up[2], nu).sum()
            - loglik_terms(eps, dn[0], dn[1], dn[2], nu).sum()
        ) / (2 * h[j])
    return g


def fit_garch(eps: np.ndarray, dist: str = "normal", se: bool = True) -> GarchFit:
    """Maximize the (Q)ML likelihood by L-BFGS-B on the unconstrained parameters."""
    eps = np.asarray(eps, dtype=float)
    v = float(np.var(eps))
    if not np.isfinite(v) or v <= 0:
        return GarchFit(math.nan, math.nan, math.nan, math.nan, math.nan, False, np.full(3, np.nan))
    theta0 = [math.log(0.05 * v), 2.9, -2.3] + (
        [math.log(6.0)] if dist == "t" else []
    )  # s≈.95,c≈.09

    def neg(theta: np.ndarray) -> float:
        val = -float(loglik_terms(eps, *_natural(theta)).sum())
        return val if np.isfinite(val) else 1e300

    res = optimize.minimize(neg, np.array(theta0), method="L-BFGS-B")
    omega, alpha, beta, nu = _natural(res.x)
    ses = _sandwich_se(eps, np.array([omega, alpha, beta]), nu) if se else np.full(3, np.nan)
    return GarchFit(omega, alpha, beta, nu, -float(res.fun), bool(res.success), ses)


def monthly_forecast(fit: GarchFit, sigma2_next: float, n_days: int) -> float:
    """D-G3: sum_{h=1..n} E_t sigma^2_{d+h} = n sbar + (s_next - sbar)(1 - phi^n)/(1 - phi)."""
    phi = fit.persistence
    sbar = fit.omega / (1.0 - phi)
    return n_days * sbar + (sigma2_next - sbar) * (1.0 - phi**n_days) / (1.0 - phi)


def simulate(
    n: int, omega: float, alpha: float, beta: float, rng: np.random.Generator,
    nu: float = math.inf, burn: int = 500,
) -> np.ndarray:  # fmt: skip
    """GARCH(1,1) path with Gaussian or unit-variance t innovations."""
    if math.isinf(nu):
        z = rng.standard_normal(n + burn)
    else:
        z = rng.standard_t(nu, n + burn) * math.sqrt((nu - 2) / nu)
    eps = np.empty(n + burn)
    s2 = omega / (1 - alpha - beta)
    for d in range(n + burn):
        eps[d] = math.sqrt(s2) * z[d]
        s2 = omega + alpha * eps[d] ** 2 + beta * s2
    return eps[burn:]
