"""Reality Check / SPA / stepM (docs/math/data_snooping.md §1, §3): unit cases and a reduced
size/power simulation (the full 1,000-replication study is scripts/snooping/validate.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from project.evaluation.bootstrap import stationary_indices
from project.evaluation.snooping import boot_means, common_block, spa_test, stepm


def ar_panel(rng: np.random.Generator, t: int, k: int, mu: np.ndarray, phi: float = 0.3,
             rho: float = 0.5) -> np.ndarray:  # fmt: skip
    """AR(1) columns with equicorrelated innovations (corr rho), unit variance, means mu."""
    e = math.sqrt(rho) * rng.standard_normal((t, 1)) + math.sqrt(1 - rho) * rng.standard_normal(
        (t, k)
    )
    x = np.empty((t, k))
    x[0] = e[0]
    for s in range(1, t):
        x[s] = phi * x[s - 1] + math.sqrt(1 - phi**2) * e[s]
    out: np.ndarray = x + mu
    return out


def test_boot_means_share_indices_across_candidates() -> None:
    d = np.arange(12.0).reshape(6, 2)
    idx = np.array([[0, 0, 0, 0, 0, 0], [5, 5, 5, 5, 5, 5]])
    np.testing.assert_allclose(boot_means(d, idx), [[0.0, 1.0], [10.0, 11.0]])


def test_recentring_rules_order_the_pvalues() -> None:
    """mu^l <= mu^c <= mu^u = 0 pointwise, so p_l <= p_c <= p_u (Hansen 2005, §2)."""
    rng = np.random.default_rng(1)
    mu = np.r_[0.15, np.full(9, -0.5)]
    d = ar_panel(rng, 240, 10, mu)
    r = spa_test(d, stationary_indices(240, 4.0, 999, rng))
    assert r.p_spa_l <= r.p_spa_c <= r.p_spa_u
    assert r.t_spa == pytest.approx(max(float(np.max(math.sqrt(240) * r.dbar / r.omega)), 0.0))


def test_strong_signal_rejects_and_stepm_finds_it() -> None:
    rng = np.random.default_rng(2)
    mu = np.r_[0.6, np.zeros(5)]
    d = ar_panel(rng, 300, 6, mu)
    idx = stationary_indices(300, 4.0, 999, rng)
    r = spa_test(d, idx)
    assert r.p_spa_c < 0.01 and r.p_rc < 0.01
    assert stepm(d, idx) == [0]


def test_zero_variance_candidate_is_refused() -> None:
    d = np.c_[np.random.default_rng(3).standard_normal(50), np.zeros(50)]
    with pytest.raises(ValueError):
        spa_test(d, stationary_indices(50, 2.0, 99, np.random.default_rng(4)))


@pytest.mark.parametrize(("phi", "rho", "k", "block"), [(0.0, 0.0, 21, 1.0), (0.3, 0.5, 1, None)])
def test_size_under_the_null_reduced(phi: float, rho: float, k: int, block: float | None) -> None:
    """Correctness check of the p-values: i.i.d. with K = 21 (block 1), and AR(1) 0.3 with one
    candidate (data-driven block). Rejection at 5% over 200 replications must stay below the
    binomial 99% upper bound for p = 0.05 (0.088).

    Not covered here: K = 21 with AR(1) 0.3 over-rejects (about 9-11% at T = 285 and 1,000);
    data_snooping.md §3 records this as a failed acceptance check awaiting a decision."""
    rng = np.random.default_rng(20261214)
    rej_c = rej_rc = 0
    for _ in range(200):
        d = ar_panel(rng, 285, k, np.zeros(k), phi=phi, rho=rho)
        b = block if block is not None else max(1.0, common_block(d))
        r = spa_test(d, stationary_indices(285, b, 299, rng))
        rej_c += r.p_spa_c < 0.05
        rej_rc += r.p_rc < 0.05
    assert rej_c / 200 <= 0.088 and rej_rc / 200 <= 0.088


def test_spa_beats_rc_when_poor_candidates_are_added() -> None:
    """One mean +0.2, fifteen at -0.2 (Hansen's power argument): SPA_c rejects at least as
    often as RC (reduced: 100 replications, T = 285)."""
    rng = np.random.default_rng(7)
    mu = np.r_[0.2, np.full(15, -0.2), np.zeros(5)]
    rc = spa = 0
    for _ in range(100):
        d = ar_panel(rng, 285, 21, mu)
        r = spa_test(d, stationary_indices(285, 4.0, 299, rng))
        rc += r.p_rc < 0.05
        spa += r.p_spa_c < 0.05
    assert spa >= rc and spa > 30


def test_all_negative_candidates_never_reject() -> None:
    """Regression: with every t_k < 0, T_SPA = 0 and p must be 1 (it was ~0 with a strict '>')."""
    rng = np.random.default_rng(5)
    d = rng.standard_normal((285, 3)) - 0.3
    r = spa_test(d, stationary_indices(285, 1.0, 499, rng))
    assert r.t_spa == 0.0 and r.p_spa_c == 1.0 and r.p_spa_l == 1.0 and r.p_spa_u == 1.0


def test_null_model_recovers_its_dependence() -> None:
    """Simulation recovery: fit -> simulate a long panel -> refit gives back phi, sd and R."""
    from project.evaluation.snooping import fit_null, simulate_null

    rng = np.random.default_rng(9)
    chol = np.linalg.cholesky(np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.0], [-0.3, 0.0, 1.0]]))
    from project.evaluation.snooping import NullModel

    true = NullModel(np.array([0.3, -0.1, 0.5]), np.array([0.1, 2.0, 1.0]), chol)
    x = simulate_null(true, 200_000, rng)
    est = fit_null(x)
    np.testing.assert_allclose(est.phi, true.phi, atol=0.01)
    np.testing.assert_allclose(est.sd, true.sd, rtol=0.02)
    np.testing.assert_allclose(est.chol @ est.chol.T, chol @ chol.T, atol=0.01)
    np.testing.assert_allclose(x.mean(axis=0) / true.sd, 0.0, atol=0.02)
