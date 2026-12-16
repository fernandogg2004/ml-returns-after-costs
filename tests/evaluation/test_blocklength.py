"""Block-length tests against Patton, Politis & White (2009), Tables 1-2 (evaluation.md §9.3)."""

from __future__ import annotations

import numpy as np
import pytest

from project.evaluation.blocklength import block_length, theoretical_block


def ar1_truth(rho: float) -> tuple[float, float]:
    """Unit-variance innovations: gamma(k) = rho^|k| / (1 - rho^2), so
    g(0) = sum_k gamma(k) = 1 / (1 - rho)^2 and
    G = sum_k |k| gamma(k) = 2 rho / ((1 - rho^2) (1 - rho)^2)."""
    return 2 * rho / ((1 - rho**2) * (1 - rho) ** 2), 1 / (1 - rho) ** 2


@pytest.mark.parametrize(
    ("rho", "n", "table1"),
    [(0.7, 200, 11.47), (0.7, 800, 18.20), (0.1, 200, 2.01), (0.1, 800, 3.20),
     (-0.4, 200, 5.66), (-0.4, 800, 8.99)],
)  # fmt: skip
def test_theoretical_block_reproduces_table_1(rho: float, n: int, table1: float) -> None:
    assert theoretical_block(*ar1_truth(rho), n) == pytest.approx(table1, abs=0.006)


def ar1(rng: np.random.Generator, rho: float, n: int) -> np.ndarray:
    z = rng.normal(size=n + 500)
    x = np.empty_like(z)
    x[0] = z[0]
    for t in range(1, z.size):
        x[t] = rho * x[t - 1] + z[t]
    return x[500:]  # burn-in: start in the stationary law


@pytest.mark.parametrize(("rho", "table2_mean"), [(0.7, 0.927), (-0.4, 1.081)])
def test_estimator_reproduces_table_2_mean_ratio(rho: float, table2_mean: float) -> None:
    """N = 800, 1000 series in the paper; 300 here. Paper's st. dev. of the ratio: 0.244 and
    0.368, so the MC s.e. of our mean is <= 0.022; accept within 3.5 s.e."""
    rng = np.random.default_rng(int(10 * rho) + 20)
    b_opt = theoretical_block(*ar1_truth(rho), 800)
    ratios = [block_length(ar1(rng, rho, 800)) / b_opt for _ in range(300)]
    assert np.mean(ratios) == pytest.approx(table2_mean, abs=3.5 * 0.022)


def test_short_blocks_for_white_noise_long_for_persistence_and_cap() -> None:
    rng = np.random.default_rng(5)
    assert block_length(rng.normal(size=500)) <= 3.0
    cap = np.ceil(min(3 * np.sqrt(143), 143 / 3))
    for rho in (0.95, 0.99):
        b = block_length(ar1(rng, rho, 143))
        assert 8.0 <= b <= cap  # persistent series: long blocks, never above b_max
    with pytest.raises(ValueError):
        block_length(np.ones(5))
