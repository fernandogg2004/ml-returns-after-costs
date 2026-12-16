"""Simplex QP tests (policies.md §11.1-11.2): projection, water-filling, brute force, Lemmas 1-2."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.policies.qp import fw_gap, project_simplex, simplex_qp

seeds = st.integers(0, 10**6)


def spd(rng: np.random.Generator, n: int, cond: float = 50.0) -> np.ndarray:
    """Random SPD matrix with eigenvalues in [1, cond] (scaled to monthly-variance size)."""
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return 1e-3 * (u * np.geomspace(1, cond, n)) @ u.T


@settings(deadline=None)  # timing varies under load; correctness is what matters
@given(seeds, st.integers(1, 30), st.floats(0.1, 100))
def test_projection_is_feasible_idempotent_and_closest(seed: int, n: int, total: float) -> None:
    rng = np.random.default_rng(seed)
    v = rng.normal(scale=3, size=n)
    p = project_simplex(v, total)
    assert (p >= 0).all() and p.sum() == pytest.approx(total, rel=1e-12)
    assert np.allclose(project_simplex(p, total), p, atol=1e-12)
    for _ in range(5):  # no random feasible point is closer to v
        y = rng.dirichlet(np.ones(n)) * total
        assert np.linalg.norm(v - p) <= np.linalg.norm(v - y) + 1e-12


def water_filling(d: np.ndarray, a: float) -> np.ndarray:
    """Proposition 2, with nu found by bisection (independent of the solver)."""
    lo, hi = d.min() - a, d.max()
    for _ in range(200):
        nu = (lo + hi) / 2
        lo, hi = (nu, hi) if np.maximum(d - nu, 0).sum() > a else (lo, nu)
    out: np.ndarray = np.maximum(d - (lo + hi) / 2, 0)
    return out


@settings(deadline=None)  # timing varies under load; correctness is what matters
@given(seeds, st.integers(2, 49), st.floats(1, 1000))
def test_identity_case_is_water_filling(seed: int, n: int, a: float) -> None:
    d = np.random.default_rng(seed).normal(scale=100, size=n)
    res = simplex_qp(np.eye(n), d, a)  # 1/2 |b - d|^2 = 1/2 b'b - d'b + const
    assert np.allclose(res.x, water_filling(d, a), atol=1e-7 * max(1.0, a))


def brute_force(Q: np.ndarray, q: np.ndarray, total: float) -> np.ndarray:
    """Enumerate supports; keep the best KKT-feasible equality-constrained solution."""
    n, best, fbest = q.size, None, np.inf
    for k in range(1, n + 1):
        for s in itertools.combinations(range(n), k):
            idx = list(s)
            m = np.zeros((k + 1, k + 1))
            m[:k, :k], m[:k, k], m[k, :k] = Q[np.ix_(idx, idx)], 1.0, 1.0
            sol = np.linalg.solve(m, np.append(q[idx], total))
            if (sol[:k] < -1e-12).any():
                continue
            x = np.zeros(n)
            x[idx] = sol[:k]
            f = 0.5 * x @ Q @ x - q @ x
            if f < fbest:
                best, fbest = x, f
    assert best is not None
    return best


@settings(max_examples=60, deadline=None)
@given(seeds, st.integers(1, 6), st.floats(1, 10))
def test_matches_brute_force_small(seed: int, n: int, gamma: float) -> None:
    rng = np.random.default_rng(seed)
    Q, mu = gamma * spd(rng, n), rng.normal(scale=0.01, size=n)
    res = simplex_qp(Q, mu)
    assert np.allclose(res.x, brute_force(Q, mu, 1.0), atol=1e-8)
    assert res.gap <= 1e-10 * (np.linalg.eigvalsh(Q)[-1] + np.abs(mu).max()) + 1e-300


@settings(deadline=None)  # timing varies under load; correctness is what matters
@given(seeds, st.floats(-0.05, 0.05))
def test_lemma1_level_invariance(seed: int, c: float) -> None:
    rng = np.random.default_rng(seed)
    Q, mu = 5 * spd(rng, 49), rng.normal(scale=0.005, size=49)
    assert np.allclose(simplex_qp(Q, mu).x, simplex_qp(Q, mu + c).x, atol=1e-8)


@settings(deadline=None)  # timing varies under load; correctness is what matters
@given(seeds, st.floats(1, 10))
def test_lemma2_stability_bound(seed: int, gamma: float) -> None:
    rng = np.random.default_rng(seed)
    S = spd(rng, 49)
    m1, m2 = rng.normal(scale=0.005, size=(2, 49))
    w1, w2 = simplex_qp(gamma * S, m1).x, simplex_qp(gamma * S, m2).x
    dw, dm = w1 - w2, m1 - m2
    lhs = np.sqrt(dw @ S @ dw)
    rhs = np.sqrt(dm @ np.linalg.solve(S, dm)) / gamma  # ||dm||_{S^-1} via solve, no inverse
    assert lhs <= rhs * (1 + 1e-6) + 1e-9


def test_certificate_and_errors() -> None:
    rng = np.random.default_rng(1)
    Q, q = spd(rng, 10), rng.normal(size=10)
    res = simplex_qp(Q, q, 3.0)
    assert res.gap == pytest.approx(fw_gap(Q, q, res.x, 3.0)) and res.x.sum() == pytest.approx(3)
    with pytest.raises(ValueError, match="semidefinite"):
        simplex_qp(-np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="positive"):
        project_simplex(np.ones(3), 0.0)


@settings(max_examples=150, deadline=None)
@given(seeds, st.integers(2, 49), st.sampled_from([10.0, 1e3, 1e5]), st.floats(0.5, 500))
def test_active_set_path_equals_fista(seed: int, n: int, cond: float, total: float) -> None:
    """Same certificate, strictly convex problem: the two paths return the same solution."""
    rng = np.random.default_rng(seed)
    Q, q = spd(rng, n, cond), rng.normal(scale=0.01, size=n)
    auto, ref = simplex_qp(Q, q, total), simplex_qp(Q, q, total, method="fista")
    assert ref.method == "fista"
    assert np.allclose(auto.x, ref.x, atol=1e-7 * total)
    assert auto.gap <= 1e-10 * (np.linalg.eigvalsh(Q)[-1] * total**2 + np.abs(q).max() * total)


def test_singular_q_still_certifies() -> None:
    """Rank-1 PSD Q: the KKT system can be singular, so the solver may fall back to FISTA."""
    v = np.array([1.0, 2.0, 3.0])
    res = simplex_qp(np.outer(v, v), np.array([0.1, 0.0, 0.2]), 1.0)
    assert res.x.sum() == pytest.approx(1.0) and (res.x >= 0).all()
