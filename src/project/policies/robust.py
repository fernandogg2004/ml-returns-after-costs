"""Robust mean-variance target on the simplex (docs/math/adp.md Part A).

    w^R = argmax_{w in simplex}  mu'w - eps ||P w|| - gamma/2 w' Sigma w,   P = I - 11'/N,

the worst case of mu'w over {mu + u : 1'u = 0, ||u|| <= eps} (Proposition 1). On the simplex
||Pw|| = ||w - 1/N||. By Proposition 2 w^R is unique, and equals 1/N iff eps >= eps_bar with
eps_bar = ||P (mu - gamma Sigma 1/N)||.

Method (adp.md §4): ||Pw|| = min_{tau > 0} (||Pw||^2 / tau + tau) / 2 makes the problem a convex
one-dimensional search over tau whose inner problem is a simplex QP with gamma Sigma + (eps/tau) P.
Certificate: the Frank-Wolfe gap of the original objective, which is differentiable for w != 1/N.
Units: mu, eps in 1/month; gamma dimensionless; the gap in the objective's unit (1/month).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from project.policies.qp import simplex_qp

GAP_TOL = 1e-8  # 1/month: one ten-thousandth of a basis point


@dataclass(frozen=True)
class RobustTarget:
    w: np.ndarray
    gap: float  # upper bound on the objective shortfall (0 for the exact case w = 1/N)
    at_equal_weight: bool


def center(v: np.ndarray) -> np.ndarray:
    """P v: subtract the cross-sectional mean."""
    out: np.ndarray = v - v.mean()
    return out


def radius(mu: np.ndarray, kappa: float) -> float:
    """eps = kappa ||P mu|| (adp.md §3); kappa = 1 is the smallest set containing 'no signal'."""
    if kappa < 0:
        raise ValueError("kappa must be non-negative")
    return kappa * float(np.linalg.norm(center(mu)))


def equal_weight_threshold(mu: np.ndarray, sigma: np.ndarray, gamma: float) -> float:
    """eps_bar of Proposition 2 (ii)."""
    n = mu.size
    return float(np.linalg.norm(center(mu - gamma * sigma @ np.full(n, 1 / n))))


def robust_gap(w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, gamma: float, eps: float) -> float:
    """Frank-Wolfe gap of the negated objective at w != 1/N: >= f(w) - f*, 0 iff optimal."""
    d = center(w)
    g = gamma * sigma @ w - mu + (eps * d / np.linalg.norm(d) if eps > 0 else 0.0)
    return float(g @ w - g.min())


def robust_target(mu: np.ndarray, sigma: np.ndarray, gamma: float, eps: float) -> RobustTarget:
    if gamma <= 0 or eps < 0:
        raise ValueError("need gamma > 0 and eps >= 0")
    n = mu.size
    if eps == 0:
        res = simplex_qp(gamma * sigma, mu, 1.0)
        return RobustTarget(res.x, res.gap, False)
    if eps >= equal_weight_threshold(mu, sigma, gamma):
        return RobustTarget(np.full(n, 1 / n), 0.0, True)
    proj = np.eye(n) - 1 / n

    def inner(log_tau: float) -> np.ndarray:
        return simplex_qp(gamma * sigma + eps * np.exp(-log_tau) * proj, mu, 1.0).x

    def value(log_tau: float) -> float:
        w, tau = inner(log_tau), float(np.exp(log_tau))
        d = center(w)
        return float(gamma / 2 * w @ sigma @ w - mu @ w + eps / 2 * (d @ d / tau + tau))

    # tau* = ||P w^R|| <= 1; convex in tau, hence unimodal in log tau
    fit = minimize_scalar(value, bounds=(np.log(1e-8), 0.0), method="bounded",
                          options={"xatol": 1e-9, "maxiter": 200})  # fmt: skip
    # near the optimum value() is flat to rounding; a few fixed-point steps tau <- ||P w(tau)||
    # sharpen it, and the step with the smallest certified gap is kept
    w = inner(float(fit.x))
    best, gap = w, robust_gap(w, mu, sigma, gamma, eps)
    for _ in range(20):
        if gap <= GAP_TOL / 100:
            break
        w = inner(float(np.log(np.linalg.norm(center(w)))))
        new = robust_gap(w, mu, sigma, gamma, eps)
        if new < gap:
            best, gap = w, new
    if gap > GAP_TOL:
        raise RuntimeError(f"robust_target did not certify: gap {gap:.3g}")
    return RobustTarget(best, gap, False)
