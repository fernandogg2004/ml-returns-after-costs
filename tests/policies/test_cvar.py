"""Tests for the mean-CVaR target (tail_risk.md Part B; V5)."""

from __future__ import annotations

import numpy as np
import pytest

from project.policies.cvar import cvar, cvar_target


def test_cvar_hand_case() -> None:
    # losses of a one-asset portfolio: 0.10, 0.05, 0, -0.02, -0.03; beta = 0.6 -> mean of worst 2
    sc = -np.array([[0.10], [0.05], [0.0], [-0.02], [-0.03]])
    assert cvar(np.array([1.0]), sc, 0.6) == pytest.approx(0.075, abs=1e-12)
    # beta = 0.7 -> worst 1.5 scenarios: (0.10 + 0.5 * 0.05) / 1.5
    assert cvar(np.array([1.0]), sc, 0.7) == pytest.approx(0.125 / 1.5, abs=1e-12)


def _problem(seed: int, s: int = 60, n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r = 0.01 + 0.05 * rng.standard_t(5, (s, n))
    mu = rng.normal(0.008, 0.004, n)
    w_ref = rng.dirichlet(np.ones(n))
    return mu, r, w_ref


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v5_lp_cvar_matches_brute_force_and_is_optimal(seed: int) -> None:
    mu, r, w_ref = _problem(seed)
    res = cvar_target(mu, r, 0.9, 1.0, w_ref)
    assert res.w.min() >= 0 and res.w.sum() == pytest.approx(1.0, abs=1e-12)
    assert res.cvar == pytest.approx(cvar(res.w, r, 0.9), abs=1e-12)
    rng = np.random.default_rng(seed + 10)
    for w in rng.dirichlet(np.ones(len(mu)), 2000):
        assert mu @ w - cvar(w, r, 0.9) <= res.objective + 1e-8


def test_lam_zero_picks_the_highest_mean() -> None:
    mu, r, w_ref = _problem(3)
    res = cvar_target(mu, r, 0.9, 0.0, w_ref)
    assert res.w[np.argmax(mu)] == pytest.approx(1.0, abs=1e-6)  # stage-2 slack, see module


def test_tie_break_is_deterministic_and_nearest_to_reference() -> None:
    """B1 counterexample: two identical assets, so every split is optimal; pick the nearest."""
    mu, r, _ = _problem(4, n=3)
    r = np.column_stack([r[:, 0], r[:, 0], r[:, 0] - 0.07])
    mu = np.array([0.02, 0.02, -0.05])  # third asset worse in every scenario and in mean
    w_ref = np.array([0.1, 0.6, 0.3])
    a = cvar_target(mu, r, 0.9, 0.5, w_ref)
    b = cvar_target(mu, r, 0.9, 0.5, w_ref)
    np.testing.assert_array_equal(a.w, b.w)
    assert a.w[2] == pytest.approx(0.0, abs=1e-6)
    # nearest optimal split to (0.1, 0.6) on w1 + w2 = 1 at L1: any w1 in [0.1, 0.4] costs 0.6
    assert a.tie_l1 == pytest.approx(0.6, abs=1e-6)
    assert 0.1 - 1e-6 <= a.w[0] <= 0.4 + 1e-6


def test_dimension_scaling() -> None:
    """Scaling mu and returns by c > 0 leaves w unchanged and scales objective and CVaR by c."""
    mu, r, w_ref = _problem(5)
    a = cvar_target(mu, r, 0.9, 2.0, w_ref)
    b = cvar_target(3.0 * mu, 3.0 * r, 0.9, 2.0, w_ref)
    np.testing.assert_allclose(a.w, b.w, atol=1e-6)
    assert b.objective == pytest.approx(3.0 * a.objective, rel=1e-6)
    assert b.cvar == pytest.approx(3.0 * a.cvar, rel=1e-6)


def test_bad_inputs() -> None:
    mu, r, w_ref = _problem(6)
    with pytest.raises(ValueError):
        cvar_target(mu[:-1], r, 0.9, 1.0, w_ref)
    with pytest.raises(ValueError):
        cvar_target(mu, r, 1.0, 1.0, w_ref)
