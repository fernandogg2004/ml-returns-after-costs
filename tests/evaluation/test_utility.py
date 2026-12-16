"""Certainty-equivalent tests (evaluation.md §3, §9.1)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from project.evaluation.utility import ce_standard_error, certainty_equivalent

gammas = st.sampled_from([1.0, 2.0, 5.0, 10.0])


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0, 10.0])
def test_lognormal_closed_form(gamma: float) -> None:
    """log W ~ N(mu, s^2): CE = exp(mu + (1 - gamma) s^2 / 2); checked within 4 MC s.e."""
    rng = np.random.default_rng(int(gamma))
    mu, s = np.log(20_000.0), 0.15
    w = np.exp(rng.normal(mu, s, 400_000))
    ce, se = certainty_equivalent(w, gamma), ce_standard_error(w, gamma)
    assert abs(ce - np.exp(mu + (1 - gamma) * s**2 / 2)) < 4 * se


@given(st.lists(st.floats(1.0, 1e6), min_size=2, max_size=50), gammas, st.floats(1e-3, 1e3))
def test_homogeneous_and_below_the_mean(ws: list[float], gamma: float, c: float) -> None:
    w = np.array(ws)
    ce = certainty_equivalent(w, gamma)
    assert certainty_equivalent(c * w, gamma) == pytest.approx(c * ce, rel=1e-9)
    assert ce <= w.mean() * (1 + 1e-12) and ce >= w.min() * (1 - 1e-12)  # Jensen; monotone U


def test_lemma1_zero_wealth_and_input_errors() -> None:
    w = np.array([100.0, 50.0, 0.0])
    assert certainty_equivalent(w, 5.0) == 0.0 and np.isnan(ce_standard_error(w, 5.0))
    assert certainty_equivalent(np.array([100.0, -1.0]), 1.0) == 0.0
    assert certainty_equivalent(np.array([0.0, 4.0]), 0.5) == pytest.approx(1.0)  # (0+2)/2 squared
    with pytest.raises(ValueError, match="undefined"):
        certainty_equivalent(np.array([-1.0, 4.0]), 0.5)
    with pytest.raises(ValueError):
        certainty_equivalent(np.array([]), 5.0)


def test_extreme_magnitudes_do_not_overflow() -> None:
    """gamma = 10 with W = 1e-40 would give W^-9 = 1e360 (overflow) without log-sum-exp."""
    w = np.array([1e-40, 1e-40])
    assert certainty_equivalent(w, 10.0) == pytest.approx(1e-40, rel=1e-9)
    w = np.array([1e300, 1e-300])
    assert certainty_equivalent(w, 10.0) == pytest.approx(1e-300 * 2 ** (1 / 9), rel=1e-9)


def test_delta_method_standard_error_matches_simulation() -> None:
    rng = np.random.default_rng(3)
    draws = np.exp(rng.normal(np.log(1e4), 0.3, (2000, 500)))
    ces = np.array([certainty_equivalent(d, 5.0) for d in draws])
    ses = np.array([ce_standard_error(d, 5.0) for d in draws])
    assert np.median(ses) == pytest.approx(ces.std(ddof=1), rel=0.15)
