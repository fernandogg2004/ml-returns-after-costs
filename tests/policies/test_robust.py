"""Robust target (adp.md §2-§4): checks V1 and V2."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize

from project.policies.qp import simplex_qp
from project.policies.robust import (
    center,
    equal_weight_threshold,
    radius,
    robust_gap,
    robust_target,
)


def problem(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n + 3)) * 0.02
    return rng.normal(0.0, 0.01, n), a @ a.T / 3 + 1e-4 * np.eye(n)


def objective(w: np.ndarray, mu: np.ndarray, s: np.ndarray, g: float, eps: float) -> float:
    return float(mu @ w - eps * np.linalg.norm(center(w)) - g / 2 * w @ s @ w)


def test_zero_radius_is_the_mean_variance_target() -> None:
    mu, s = problem(0, 8)
    np.testing.assert_array_equal(robust_target(mu, s, 5.0, 0.0).w, simplex_qp(5.0 * s, mu, 1.0).x)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 12), frac=st.floats(0.01, 0.999))
def test_certified_feasible_and_switch_at_threshold(seed: int, n: int, frac: float) -> None:
    mu, s = problem(seed, n)
    bar = equal_weight_threshold(mu, s, 5.0)
    res = robust_target(mu, s, 5.0, frac * bar)
    assert res.gap <= 1e-8
    assert res.w.min() >= 0 and res.w.sum() == pytest.approx(1.0, abs=1e-9)
    ew = np.full(n, 1 / n)
    assert not res.at_equal_weight  # strictly below the threshold 1/N is not optimal
    assert objective(res.w, mu, s, 5.0, frac * bar) >= objective(ew, mu, s, 5.0, frac * bar)
    np.testing.assert_allclose(robust_target(mu, s, 5.0, bar * 1.0001).w, ew)


@pytest.mark.parametrize("seed", range(6))
def test_agrees_with_a_general_solver(seed: int) -> None:
    mu, s = problem(seed, 4)
    eps = 0.5 * equal_weight_threshold(mu, s, 5.0)
    res = robust_target(mu, s, 5.0, eps)
    starts = np.random.default_rng(seed).dirichlet(np.ones(4), 8)
    best = max(
        -minimize(
            lambda w: -objective(w, mu, s, 5.0, eps) * 1e3,
            w0,
            bounds=[(0, 1)] * 4,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1e-14, "maxiter": 1000},
        ).fun
        / 1e3
        for w0 in starts
    )
    assert objective(res.w, mu, s, 5.0, eps) == pytest.approx(best, abs=1e-8)


def test_level_of_the_forecast_does_not_matter() -> None:
    mu, s = problem(3, 10)
    eps = radius(mu, 0.5)
    assert radius(mu + 0.02, 0.5) == pytest.approx(eps)
    a, b = robust_target(mu, s, 5.0, eps).w, robust_target(mu + 0.02, s, 5.0, eps).w
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_inner_minimum_is_attained_by_the_stated_error() -> None:  # Proposition 1
    rng = np.random.default_rng(4)
    w, eps = rng.dirichlet(np.ones(6)), 0.03
    worst = -eps * center(w) / np.linalg.norm(center(w))
    assert worst.sum() == pytest.approx(0.0, abs=1e-15)
    assert worst @ w == pytest.approx(-eps * np.linalg.norm(center(w)))
    u = rng.normal(size=(20_000, 6))
    u -= u.mean(axis=1, keepdims=True)
    u *= eps / np.linalg.norm(u, axis=1, keepdims=True)
    assert float(np.min(u @ w)) >= worst @ w - 1e-15
    assert np.linalg.norm(center(w)) == pytest.approx(np.sqrt(w @ w - 1 / 6))


def test_volatility_penalty_is_a_higher_risk_aversion() -> None:  # Proposition 3
    mu, s = problem(5, 8)
    kappa, gamma = 0.2, 5.0
    w = np.full(8, 1 / 8)
    for _ in range(500):  # fixed point gamma' = gamma + kappa / vol(w)
        w = simplex_qp((gamma + kappa / np.sqrt(w @ s @ w)) * s, mu, 1.0).x
    grad = gamma * s @ w + kappa * s @ w / np.sqrt(w @ s @ w) - mu  # of the penalized problem
    assert grad @ w - grad.min() <= 1e-9


def test_wasserstein_worst_case() -> None:  # Proposition 4, discrete distributions
    rng = np.random.default_rng(6)
    r, w, eps = rng.normal(0, 0.05, (40, 5)), rng.dirichlet(np.ones(5)), 0.01
    bound = (r @ w).mean() - eps * np.linalg.norm(center(w))
    shift = -eps * center(w) / np.linalg.norm(center(w))
    assert ((r + shift) @ w).mean() == pytest.approx(bound)  # cost eps, attains the bound
    for _ in range(200):  # any transport plan of mean cost <= eps stays above it
        d = rng.normal(size=r.shape) * rng.exponential(size=(40, 1))
        d -= d.mean(axis=1, keepdims=True)
        d *= eps / np.linalg.norm(d, axis=1).mean()
        assert ((r + d) @ w).mean() >= bound - 1e-15


def test_gap_detects_a_wrong_portfolio() -> None:
    mu, s = problem(7, 6)
    eps = 0.3 * equal_weight_threshold(mu, s, 5.0)
    assert robust_gap(simplex_qp(5.0 * s, mu, 1.0).x, mu, s, 5.0, eps) > 1e-6
    with pytest.raises(ValueError):
        robust_target(mu, s, 0.0, eps)
