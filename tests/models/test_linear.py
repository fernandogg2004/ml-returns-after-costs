"""Acceptance tests for ridge and elastic net (return_forecasting.md §7.1-7.2; Proposition 2)."""

from __future__ import annotations

import numpy as np
import pytest

from project.models.linear import elastic_net, lambda_max, ridge_path


def data(n: int = 300, p: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, p))
    beta = np.array([1.0, 0.0, 0.0, -0.5, 0.0, 0.25])[:p]
    return x, 0.3 + x @ beta + rng.normal(0, 0.5, n), beta


def test_ridge_matches_augmented_least_squares() -> None:
    x, y, _ = data()
    n, p = x.shape
    for lam in (1e-3, 0.1, 10.0):
        fit = ridge_path(x, y, [lam])[0]
        xc, yc = x - x.mean(0), y - y.mean()
        aug_x = np.vstack([xc, np.sqrt(n * lam) * np.eye(p)])
        aug_y = np.concatenate([yc, np.zeros(p)])
        expected, *_ = np.linalg.lstsq(aug_x, aug_y, rcond=None)
        np.testing.assert_allclose(fit.coef, expected, atol=1e-10)


def test_ridge_tends_to_ols() -> None:
    x, y, _ = data()
    ols, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)
    fit = ridge_path(x, y, [1e-12])[0]
    np.testing.assert_allclose([fit.intercept, *fit.coef], ols, atol=1e-8)


def test_ridge_bias_matches_proposition_2() -> None:
    """E[b_lam] - b = -n lam V diag(1/(d^2 + n lam)) V' b, for fixed X (per-n scaling)."""
    rng = np.random.default_rng(1)
    x, _, beta = data(n=120)
    lam = 0.05
    n = len(x)
    xc = x - x.mean(0)
    _, d, vt = np.linalg.svd(xc, full_matrices=False)
    theory = -n * lam * vt.T @ np.diag(1 / (d**2 + n * lam)) @ vt @ beta
    draws = [ridge_path(x, x @ beta + rng.normal(0, 0.5, n), [lam])[0].coef for _ in range(4000)]
    mc_mean, mc_se = np.mean(draws, 0), np.std(draws, 0) / np.sqrt(4000)
    assert np.all(np.abs(mc_mean - beta - theory) < 4 * mc_se)


def test_elastic_net_alpha0_equals_ridge() -> None:
    x, y, _ = data()
    for lam in (0.01, 0.3):
        en = elastic_net(x, y, lam, 0.0, standardize=False)
        np.testing.assert_allclose(en.coef, ridge_path(x, y, [lam])[0].coef, atol=1e-7)


def test_lasso_kkt_and_sparse_recovery() -> None:
    x, y, beta = data(n=2000)
    lam = 0.05
    fit = elastic_net(x, y, lam, 1.0, standardize=False)
    xc = x - x.mean(0)
    grad = xc.T @ (y - fit.predict(x)) / len(y)  # (1/n) x_j'(y - yhat)
    nz = fit.coef != 0
    np.testing.assert_allclose(grad[nz], lam * np.sign(fit.coef[nz]), atol=1e-6)
    assert np.all(np.abs(grad[~nz]) <= lam + 1e-6)
    assert set(np.flatnonzero(nz)) == set(np.flatnonzero(beta))  # true support recovered


def test_lambda_max_zeroes_everything_and_constant_columns() -> None:
    x, y, _ = data()
    lm = lambda_max(x, y, 0.5)
    assert np.allclose(elastic_net(x, y, lm * 1.0001, 0.5).coef, 0.0)
    assert not np.allclose(elastic_net(x, y, lm * 0.5, 0.5).coef, 0.0)
    xk = np.column_stack([x, np.zeros(len(y))])  # a never-active missing indicator
    fit = elastic_net(xk, y, 0.01, 0.5)
    assert fit.coef[-1] == 0.0 and np.isfinite(fit.coef).all()
    assert ridge_path(xk, y, [0.01])[0].coef[-1] == pytest.approx(0.0, abs=1e-12)
