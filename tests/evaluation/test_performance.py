"""TWR, MWR, drawdown and IR (docs/math/diagnostics.md §2-§3, tests of §8)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.evaluation.performance import (
    annualized,
    information_ratio,
    max_drawdown,
    mwr,
    mwr_log,
    twr_returns,
)

flow = st.one_of(st.just(0.0), st.floats(1.0, 1e4))  # EUR; no subnormal flows
flows_st = st.lists(flow, min_size=2, max_size=60).filter(lambda f: f[0] > 0)


@settings(max_examples=100, deadline=None)
@given(flows_st, st.integers(0, 2**32 - 1))
def test_twr_of_buy_and_hold_is_the_price_ratio(f: list[float], seed: int) -> None:
    """Lemma 1: flows enter at the previous close, so prod(1 + r) = P_end / P_start."""
    p = np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.05, len(f) + 1)))  # p_{-1}..
    units = np.cumsum(np.array(f) / p[:-1])  # each flow buys at the close before its month
    r = twr_returns(units * p[1:], np.array(f))
    np.testing.assert_allclose(np.prod(1 + r), p[-1] / p[0], rtol=1e-9)


def test_twr_hand_computed_with_a_fee_and_a_june_tax() -> None:
    # month 0: 1,000 in, +5% on 999 after a EUR 1 fee -> 1,048.95
    # month 1: 100 in, flat prices, EUR 20 tax paid from cash -> 1,128.95
    v, f = np.array([1048.95, 1128.95]), np.array([1000.0, 100.0])
    np.testing.assert_allclose(twr_returns(v, f), [0.04895, 1128.95 / 1148.95 - 1])


def test_twr_refuses_a_month_with_no_money_at_work() -> None:
    with pytest.raises(ValueError, match="undefined"):
        twr_returns(np.array([0.0, 5.0]), np.array([0.0, 0.0]))


def test_annualized_compounds_monthly_returns() -> None:
    assert annualized(np.full(12, 0.01)) == pytest.approx(1.01**12 - 1)
    assert annualized(np.full(24, 0.01)) == pytest.approx(1.01**12 - 1)
    assert annualized(np.array([0.1, -1.0])) == -1.0


def test_mwr_with_a_single_flow_has_the_closed_form() -> None:
    f = np.zeros(120)
    f[0] = 1000.0
    assert mwr(f, 2500.0) == pytest.approx(2.5 ** (12 / 120) - 1, rel=1e-10)


@settings(max_examples=100, deadline=None)
@given(flows_st, st.floats(-0.03, 0.05))
def test_mwr_equals_twr_when_every_month_returns_the_same(f: list[float], r: float) -> None:
    fa, h = np.array(f), len(f)
    terminal = float(np.sum(fa * (1 + r) ** (h - np.arange(h))))
    assert mwr(fa, terminal) == pytest.approx((1 + r) ** 12 - 1, abs=1e-9)


@settings(max_examples=100, deadline=None)
@given(flows_st, st.floats(-3.0, 3.0))
def test_mwr_root_solves_g_far_from_zero(f: list[float], lratio: float) -> None:
    """Proposition 2's bracket holds the root for W_T from 0.1% to 1,000x the amount paid.
    Checked in log(1 + rho), where it is solved: rho itself can sit at -1 + 1e-11 after a large
    short-lived loss, and 1 + rho then keeps few digits (see the catastrophic-loss test)."""
    fa, h = np.array(f), len(f)
    w = float(fa.sum() * 10**lratio)
    lhs = np.sum(fa * np.exp((h - np.arange(h)) / 12 * mwr_log(fa, w)))
    assert lhs == pytest.approx(w, rel=1e-8)


def test_mwr_of_a_catastrophic_loss_stays_in_its_range() -> None:
    f = np.zeros(12)
    f[0] = f[11] = 1.0  # the second euro is invested for one month only
    assert -1.0 <= mwr(f, 0.02) < -0.99


def test_mwr_is_nan_at_zero_wealth_and_refuses_bad_flows() -> None:
    assert np.isnan(mwr(np.array([100.0, 100.0]), 0.0))
    for bad in ([0.0, 0.0], [100.0, -1.0]):
        with pytest.raises(ValueError, match="Proposition 2"):
            mwr(np.array(bad), 50.0)


def test_max_drawdown_hand_computed() -> None:
    # index 1.1, 0.88, 0.924, 1.2012: worst fall 1.1 -> 0.88 = 20%
    assert max_drawdown(np.array([0.1, -0.2, 0.05, 0.3])) == pytest.approx(0.2)
    assert max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(0.1)  # start counts as a peak
    assert max_drawdown(np.array([0.01, 0.02])) == 0.0


def test_information_ratio_hand_computed() -> None:
    ir = information_ratio(np.array([0.02, 0.05]), np.array([0.01, 0.02]))
    assert ir == pytest.approx(np.sqrt(12) * 0.02 / np.std([0.01, 0.03], ddof=1))
    same = information_ratio(np.array([0.5, 0.75]), np.array([0.25, 0.5]))  # exact in binary
    assert np.isnan(same)
