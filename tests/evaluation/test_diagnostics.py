"""Paired inner-variance estimator (coverage_diagnosis.md D2) on a toy with known MC variance."""

from __future__ import annotations

import numpy as np
import pytest

from project.evaluation.diagnostics import paired_mc_variance


def test_recovers_inner_variance_whatever_the_outer_spread() -> None:
    """theta_k varies a lot across replicates (sd 10); each estimate is a mean of M=50 draws
    with unit variance, so v_M = 1/50 exactly; the outer spread must not leak into v_hat."""
    rng = np.random.default_rng(0)
    k, m = 4000, 50
    theta = rng.normal(0.0, 10.0, size=(k, 3))
    est = [theta + rng.normal(size=(m, k, 3)).mean(axis=0) for _ in range(2)]
    v = paired_mc_variance(*est)
    assert v.shape == (3,)
    # relative s.e. of a mean of chi^2_1 / 2 terms over k replicates: sqrt(2 / k) ~ 2.2%
    np.testing.assert_allclose(v, 1 / m, rtol=0.1)


def test_zero_when_repeats_agree_and_rejects_bad_input() -> None:
    x = np.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(paired_mc_variance(x, x), [0.0, 0.0])
    with pytest.raises(ValueError):
        paired_mc_variance(x, x[:2])
    with pytest.raises(ValueError):
        paired_mc_variance(x[:1], x[:1])
