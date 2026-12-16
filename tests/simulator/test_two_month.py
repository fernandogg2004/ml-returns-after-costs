"""Two-month rule tests (tax_scope.md §3, §6 Proposition 2, §7 cases C3-C7)."""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.simulator.two_month import Trade, fifo_results, replay

F = 1.0


def tr(seq: int, date: str, side: str, units: float, price: float, fee: float = F) -> Trade:
    return Trade(seq, pd.Timestamp(date), side, units, units * price, fee)


def test_c3_posterior_repurchase_and_release() -> None:
    log = [
        tr(0, "2010-01-04", "buy", 10, 100),
        tr(1, "2010-06-02", "sell", 10, 80),
        tr(2, "2010-07-15", "buy", 4, 82),
        tr(3, "2010-11-02", "sell", 4, 90),  # definitive: no purchase Sep 2 - Jan 2
    ]
    res = replay(log)
    # June loss -202: 4 x (-20.2) = -80.8 deferred, -121.2 recognized; November: +30 - 80.8
    assert res[2010] == pytest.approx(-121.2 + 30.0 - 80.8)  # = -172 = economic -202 + 30
    assert res[-1] == pytest.approx(0.0)


def test_c4_single_prior_purchase_exception() -> None:
    log = [tr(0, "2010-03-15", "buy", 10, 100, 0.0), tr(1, "2010-04-01", "sell", 6, 90, 0.0)]
    assert replay(log)[2010] == pytest.approx(-60.0)  # loss recognized in full


def test_c5_prior_repurchase_partial_deferral() -> None:
    log = [
        tr(0, "2010-01-04", "buy", 10, 100),
        tr(1, "2010-03-01", "buy", 5, 90),
        tr(2, "2010-04-01", "sell", 10, 85),  # FIFO consumes lot A; 5 new units remain
    ]
    res = replay(log)
    assert res[2010] == pytest.approx(-76.0) and res[-1] == pytest.approx(-76.0)


def plan_log(plan_units: float) -> list[Trade]:
    """Lot 10 @100; monthly plan buys of ``plan_units`` @90 on the 2nd; sell 10 @80 mid-April."""
    raw = [("2010-01-04", "buy", 10.0, 100.0)]
    raw += [(f"2010-{m:02d}-02", "buy", plan_units, 90.0) for m in range(2, 10)]
    raw.append(("2010-04-15", "sell", 10.0, 80.0))
    raw.sort(key=lambda r: r[0])
    return [tr(k, d, side, u, p, 0.0) for k, (d, side, u, p) in enumerate(raw)]


def test_c6_monthly_plan_defers_only_repurchased_units() -> None:
    """Loss -200 on 10 units. Window [Feb 15, Jun 15] holds 4 plan buys (2 before, 2 after).
    With 1-unit buys only 4 units count as repurchased: -80 deferred, -120 recognized.
    With buys >= 2.5 units the window repurchases all 10: the whole loss is deferred.
    (Amends tax_scope C6, which stated full deferral without the size condition.)"""
    small = replay(plan_log(1.0))
    assert small[2010] == pytest.approx(-120.0) and small[-1] == pytest.approx(-80.0)
    large = replay(plan_log(3.0))
    assert large.get(2010, 0.0) == pytest.approx(0.0) and large[-1] == pytest.approx(-200.0)


def test_c7_year_boundary() -> None:
    log = [
        tr(0, "2010-06-01", "buy", 10, 100, 0.0),
        tr(1, "2010-12-15", "sell", 10, 90, 0.0),
        tr(2, "2011-01-20", "buy", 10, 91, 0.0),
    ]
    res = replay(log)
    assert res.get(2010, 0.0) == pytest.approx(0.0) and res[-1] == pytest.approx(-100.0)


def test_alternative_readings_change_results_as_expected() -> None:
    # Prior 3 still held + posterior 4: O1-a additive (7) vs O1-b max (4) on a 10-unit loss.
    log = [
        tr(0, "2010-01-04", "buy", 10, 100, 0.0),
        tr(1, "2010-02-01", "buy", 2, 90, 0.0),
        tr(2, "2010-03-01", "buy", 1, 90, 0.0),
        tr(3, "2010-03-15", "sell", 10, 90, 0.0),  # loss -100 on lot A; 3 units remain
        tr(4, "2010-04-01", "buy", 4, 90, 0.0),
    ]
    assert replay(log, o1="a")[2010] == pytest.approx(-30.0)  # 7 of 10 units deferred
    assert replay(log, o1="b")[2010] == pytest.approx(-60.0)  # 4 of 10 units deferred
    # O3-b: a sale with a net gain defers nothing even if one slice is a loss.
    mixed = [
        tr(0, "2010-01-04", "buy", 5, 80, 0.0),
        tr(1, "2010-04-04", "buy", 5, 120, 0.0),
        tr(2, "2010-07-01", "sell", 10, 110, 0.0),  # +150 and -50, net +100
        tr(3, "2010-07-20", "buy", 5, 110, 0.0),
    ]
    assert replay(mixed, o3="a")[2010] == pytest.approx(150.0)  # -50 deferred
    assert replay(mixed, o3="b")[2010] == pytest.approx(100.0)


step = st.tuples(st.booleans(), st.integers(1, 40), st.floats(1, 20), st.floats(50, 150))
actions = st.lists(step, min_size=2, max_size=30)
READINGS = [("a", "a", "a"), ("b", "a", "a"), ("a", "b", "a"), ("a", "a", "b")]


@settings(max_examples=150, deadline=None)
@given(actions)
def test_proposition_2_deferral_is_timing_only(seq: list[tuple[bool, int, float, float]]) -> None:
    """Recognized results + outstanding deferrals = economic results, under every reading."""
    log: list[Trade] = []
    held, date = 0.0, pd.Timestamp("2010-01-04")
    for k, (is_buy, gap, units, price) in enumerate(seq):
        date = date + pd.Timedelta(days=gap)
        if is_buy or held < 1:
            log.append(Trade(k, date, "buy", units, units * price, 1.0))
            held += units
        else:
            q = min(units, held)
            log.append(Trade(k, date, "sell", q, q * price, 1.0))
            held -= q
    economic = (
        sum(t.gross - t.fee for t in log if t.side == "sell")
        - sum(t.gross + t.fee for t in log if t.side == "buy")
        + 0.0
    )
    if held > 1e-9:  # value remaining lots at cost: they have no realized result yet
        from project.simulator.lots import LotLedger

        led = LotLedger()
        for t in log:
            if t.side == "buy":
                led.buy("x", t.date, t.units, t.gross + t.fee)
            else:
                led.sell("x", t.units, t.gross - t.fee)
        economic += sum(lot.units * lot.unit_cost for lot in led.lots["x"])
    for o1, o2, o3 in READINGS:
        res = replay(log, o1, o2, o3)
        assert sum(res.values()) == pytest.approx(economic, abs=1e-6)
    assert sum(fifo_results(log).values()) == pytest.approx(economic, abs=1e-6)  # rule off
    # Selling everything afterwards must release every deferral (regression, batch 5b(f)).
    if held > 1e-9:
        end = date + pd.Timedelta(days=100)
        full = [*log, Trade(len(log), end, "sell", held, held * 100.0, 1.0)]
        for o1, o2, o3 in READINGS:
            assert replay(full, o1, o2, o3)[-1] == pytest.approx(0.0, abs=1e-9)


def test_units_carrying_a_deferral_cannot_serve_again_and_all_is_released() -> None:
    """Regression (found in batch 5b(f)): held units that already carried a deferred loss were
    counted again as free repurchase capacity, so a lot carried deferrals on more units than it
    held and part of the loss was never released when the lot was sold."""
    log = [
        tr(0, "2010-01-04", "buy", 10, 2.0, 0.0),  # lot A
        tr(1, "2010-01-05", "buy", 10, 2.0, 0.0),  # lot B
        tr(2, "2010-02-01", "sell", 12, 1.0, 0.0),  # A + 2 of B at a loss; 8 held B units serve
        tr(3, "2010-02-02", "sell", 4, 1.0, 0.0),  # 4 B units, all of them carrying a deferral
        tr(4, "2010-07-01", "sell", 4, 1.0, 0.0),  # last 4 units: nothing may stay deferred
    ]
    for o1, o2, o3 in READINGS:
        res = replay(log, o1, o2, o3)
        assert res[-1] == pytest.approx(0.0) and res[2010] == pytest.approx(-20.0)


def test_rule_off_recognizes_the_full_loss_in_the_sale_year() -> None:
    """secondary_runs.md §7a on case C7: the deferred -100 is recognized in 2010 instead."""
    log = [
        tr(0, "2010-06-01", "buy", 10, 100, 0.0),
        tr(1, "2010-12-15", "sell", 10, 90, 0.0),
        tr(2, "2011-01-20", "buy", 10, 91, 0.0),
    ]
    assert fifo_results(log) == {2010: pytest.approx(-100.0), -1: 0.0}


def test_rule_off_is_the_sum_of_fifo_slices_and_equals_a_without_losses() -> None:
    log = [
        tr(0, "2010-01-04", "buy", 10, 100),
        tr(1, "2010-03-01", "buy", 5, 90),
        tr(2, "2010-04-01", "sell", 12, 110),  # FIFO: all 10 units of buy 0, then 2 of buy 1
        tr(3, "2011-05-01", "sell", 3, 120),
    ]
    v1, v2 = (12 * 110 - 1) / 12, (3 * 120 - 1) / 3
    c1, c2 = (1000 + 1) / 10, (450 + 1) / 5
    want = {2010: 10 * (v1 - c1) + 2 * (v1 - c2), 2011: 3 * (v2 - c2), -1: 0.0}
    assert fifo_results(log) == pytest.approx(want)
    assert replay(log) == pytest.approx(want)  # no loss sale: the rule has nothing to defer
