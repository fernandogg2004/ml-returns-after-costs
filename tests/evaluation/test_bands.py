"""Sup-t band tests (evaluation.md §5, §9.2)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.evaluation.bands import (
    Band,
    breakeven_sets,
    crossing_shares,
    pointwise_crit,
    sign_changes,
    sup_t_band,
)


def correlated(rng: np.random.Generator, n: int, g: int, rho: float) -> np.ndarray:
    cov = rho * np.ones((g, g)) + (1 - rho) * np.eye(g)
    return rng.multivariate_normal(np.zeros(g), cov, size=n)


def test_single_point_equals_pointwise() -> None:
    rng = np.random.default_rng(0)
    est, reps = np.array([0.3]), rng.normal(0.3, 1.0, (999, 1))
    band = sup_t_band(est, reps, 0.05)
    assert band.crit == pytest.approx(pointwise_crit(est, reps, 0.05)[0])


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10**6), st.integers(2, 10), st.floats(0.0, 0.95))
def test_between_pointwise_and_bonferroni_exactly(seed: int, g: int, rho: float) -> None:
    rng = np.random.default_rng(seed)
    reps = correlated(rng, 400, g, rho) * rng.uniform(0.5, 2, g)
    est = reps.mean(axis=0) + rng.normal(0, 0.1, g)
    c = sup_t_band(est, reps, 0.05).crit
    assert c >= np.nanmax(pointwise_crit(est, reps, 0.05)) - 1e-12
    assert c <= np.nanmax(pointwise_crit(est, reps, 0.05 / g)) + 1e-12


def test_gaussian_coverage_with_known_correlation() -> None:
    """Truth 0 on 10 grid points, estimates ~ N(0, R) with rho = 0.7, parametric bootstrap
    replicates around each estimate: the sup-t band covers the whole truth ~95% of the time."""
    rng = np.random.default_rng(1)
    hits = 0
    sims = 1000
    for _ in range(sims):
        est = correlated(rng, 1, 10, 0.7)[0]
        reps = est + correlated(rng, 500, 10, 0.7)
        band = sup_t_band(est, reps, 0.05)
        hits += bool(((band.lower <= 0) & (band.upper >= 0)).all())
    assert hits / sims == pytest.approx(0.95, abs=0.025)  # MC s.e. ~ 0.007


def test_zero_se_points_are_excluded() -> None:
    reps = np.column_stack([np.zeros(50), np.random.default_rng(2).normal(size=50)])
    band = sup_t_band(np.array([0.0, 0.0]), reps, 0.05)
    assert band.excluded.tolist() == [True, False] and band.lower[0] == band.upper[0] == 0.0
    with pytest.raises(ValueError):
        sup_t_band(np.zeros(3), np.zeros((1, 3)), 0.05)


def test_breakeven_sets_and_crossings_by_hand() -> None:
    band = Band(np.zeros(3), np.array([-1.0, 0.0, 2.0]), np.array([1.0, 3.0, 4.0]),
                np.ones(3), 2.0, np.zeros(3, bool))  # fmt: skip
    inner, outer = breakeven_sets(band)
    assert inner.tolist() == [False, True, True] and outer.tolist() == [True, True, True]
    reps = np.array([[1, -1, 1], [1, 1, 1], [-1, 0, 2], [0, 0, 0]], float)
    assert sign_changes(reps).tolist() == [2, 0, 1, 0]
    assert crossing_shares(reps) == {"0": 0.5, "1": 0.25, ">=2": 0.25}
