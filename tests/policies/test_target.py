"""Target and option A check tests (policies.md §1, §7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.policies.target import (
    aligned,
    l1,
    option_a_check,
    policy_covariance,
    target_weights,
)
from project.risk.covariance import ShrunkCov


def test_alignment_reorders_and_rejects_missing() -> None:
    sigma = np.diag([1.0, 2.0, 3.0])  # assets A, B, C
    mu = pd.Series([0.3, 0.1], index=["C", "A"])
    m, s = aligned(mu, ["A", "B", "C"], sigma)
    assert m.tolist() == [0.3, 0.1] and s.tolist() == [[3.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="no covariance"):
        aligned(pd.Series([1.0], index=["Z"]), ["A"], np.eye(1))


def test_target_two_assets_by_hand() -> None:
    """Sigma = diag(1, 1), gamma = 1, mu = (0.2, 0): interior solution w1 - w2 = 0.2 -> (0.6, 0.4).

    KKT on the simplex: mu_i - gamma (Sigma w)_i is equal across the support.
    """
    w = target_weights(np.array([0.2, 0.0]), np.eye(2), 1.0).x
    assert w == pytest.approx([0.6, 0.4])
    corner = target_weights(np.array([5.0, 0.0]), np.eye(2), 1.0).x  # large tilt: corner
    assert corner == pytest.approx([1.0, 0.0])
    with pytest.raises(ValueError, match="gamma"):
        target_weights(np.zeros(2), np.eye(2), 0.0)


def test_zero_forecast_gives_long_only_minimum_variance() -> None:
    """mu = 0: w* is the long-only GMV portfolio, here interior: Sigma^{-1}1 / 1'Sigma^{-1}1."""
    sigma = np.diag([1.0, 2.0, 4.0])
    w = target_weights(np.zeros(3), sigma, 5.0).x
    inv = np.array([1.0, 0.5, 0.25])
    assert w == pytest.approx(inv / inv.sum())


def test_option_a_check_by_hand() -> None:
    w_usd = np.array([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5]])
    w_eur = np.array([[1.0, 0.0], [0.4, 0.6], [0.0, 1.0]])
    c = option_a_check(w_usd, w_eur)
    assert [l1(a, b) for a, b in zip(w_usd, w_eur, strict=True)] == pytest.approx([0, 0.2, 1.0])
    assert c.median_l1 == pytest.approx(0.2) and c.keep_option_a and c.months == 3
    assert c.turnover_usd == pytest.approx((0.5 + 0.0) / 2)  # 1/2 * (1.0, 0.0), averaged
    assert c.turnover_eur == pytest.approx((0.6 + 0.4) / 2)
    assert not option_a_check(w_usd, w_eur, threshold=0.1).keep_option_a
    with pytest.raises(ValueError):
        option_a_check(w_usd[:1], w_eur[:1])


def test_policy_covariance_switches_to_eur_at_first_eur_origin() -> None:
    """D-007: USD strictly before 2003-12, EUR from 2003-12; a missing EUR window is an error."""
    usd = ShrunkCov(np.eye(1), 0.1, 1.0, 1.0, 1.0)
    eur = ShrunkCov(2 * np.eye(1), 0.1, 2.0, 2.0, 1.0)
    p = pd.Period
    cu = {p("2003-11", "M"): (["A"], usd), p("2003-12", "M"): (["A"], usd)}
    ce = {p("2003-12", "M"): (["A"], eur)}
    assert policy_covariance(p("2003-11", "M"), cu, ce)[0] == "USD"
    src, assets, est = policy_covariance(p("2003-12", "M"), cu, ce)
    assert (src, assets, est.sigma[0, 0]) == ("EUR", ["A"], 2.0)
    with pytest.raises(ValueError, match="no EUR covariance"):
        policy_covariance(p("2004-01", "M"), cu, ce)
