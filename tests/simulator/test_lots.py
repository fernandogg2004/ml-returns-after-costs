"""FIFO lot ledger tests (tax_scope.md §2, case C2)."""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.simulator.lots import REL_TOL, UNIT_TOL, LotLedger

D = pd.Timestamp("2010-01-04")


def test_case_c2_fifo_partial_with_fees() -> None:
    """tax_scope C2: lot A 10 @100, lot B 10 @150 (+€1 each); sell 15 @130 (-€1)."""
    led = LotLedger()
    led.buy("X", D, 10, 10 * 100 + 1)
    led.buy("X", D + pd.Timedelta(days=90), 10, 10 * 150 + 1)
    sl = led.sell("X", 15, 15 * 130 - 1)
    assert [s.units for s in sl] == [10, 5]
    assert sl[0].result == pytest.approx(895 / 3)  # +298.33
    assert sl[1].result == pytest.approx(-605 / 6)  # -100.83
    assert sum(s.result for s in sl) == pytest.approx(197.5)
    assert led.holdings("X") == pytest.approx(5) and len(led.lots["X"]) == 1


def test_oversell_and_invalid_buys_rejected() -> None:
    led = LotLedger()
    led.buy("X", D, 2.5, 250.0)
    with pytest.raises(ValueError, match="cannot sell"):
        led.sell("X", 3.0, 300.0)
    with pytest.raises(ValueError, match="positive"):
        led.buy("X", D, 0.0, 10.0)
    led.sell("X", 2.5 + UNIT_TOL / 2, 260.0)  # float noise within tolerance is accepted
    assert "X" in led.lots and led.lots["X"] == []


trades = st.lists(
    st.tuples(st.booleans(), st.floats(0.01, 50.0), st.floats(1.0, 500.0)), min_size=1, max_size=40
)


@settings(max_examples=200, deadline=None)
@given(trades)
def test_invariants_under_random_trades(seq: list[tuple[bool, float, float]]) -> None:
    """Lots sum to holdings; FIFO order; cost basis is conserved between consumed and remaining."""
    led = LotLedger()
    bought_cost = consumed_cost = 0.0
    for k, (is_buy, units, price) in enumerate(seq):
        held = led.holdings("X")
        if is_buy or held < 0.01:
            led.buy("X", D + pd.Timedelta(days=k), units, units * price + 1.0)
            bought_cost += units * price + 1.0
        else:
            q = min(units, held)
            sl = led.sell("X", q, q * price)
            consumed_cost += sum(s.units * s.unit_cost for s in sl)
            assert [s.buy_id for s in sl] == sorted(s.buy_id for s in sl)  # oldest first
        ids = [lot.buy_id for lot in led.lots.get("X", [])]
        assert ids == sorted(ids)
    remaining_cost = sum(lot.units * lot.unit_cost for lot in led.lots.get("X", []))
    assert consumed_cost + remaining_cost == pytest.approx(bought_cost, rel=1e-9)


# 49 lots of order 1e5 units: sum(lots) minus the 49 sequential FIFO subtractions leaves
# 2.34e-9 > UNIT_TOL units (found by search; cf. the E-run failure, 2.64e6 units of Coal in 49 lots)
BIG = [152907.1088, 64821.8326, 9929.5484, 4064.9798, 195203.5304, 219070.063, 145631.9226,
       175106.225, 130515.6355, 224423.8745, 195823.2676, 756.9662, 205791.286, 8157.1795,
       175144.3416, 42239.7834, 207176.6235, 129996.5467, 72000.8825, 101502.6644, 6893.8891,
       29915.558, 160982.7971, 155360.7638, 147730.8882, 92144.2453, 239330.6636, 235402.3978,
       164561.5221, 156145.1804, 165258.3707, 93402.2496, 32509.6516, 173185.0528, 126132.502,
       74527.0259, 116651.9026, 213488.1315, 224177.0395, 85935.0677, 137210.0064, 77316.4669,
       142672.5772, 81164.903, 94049.3982, 213676.817, 54595.1067, 149602.596,
       20255.2809]  # fmt: skip


def test_selling_a_large_whole_holding_survives_rounding() -> None:
    led = LotLedger()
    for k, u in enumerate(BIG):
        led.buy("X", D + pd.Timedelta(days=k), u, u * 0.02 + 1.0)
    held = led.holdings("X")
    rem = held
    for u in BIG:
        rem -= min(u, rem)
    assert rem > UNIT_TOL  # the case the absolute tolerance alone could not handle
    sl = led.sell("X", held, held * 0.01 - 1.0)
    assert led.lots["X"] == [] and [s.buy_id for s in sl] == list(range(len(BIG)))
    assert abs(sum(s.units for s in sl) - held) <= REL_TOL * held


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(1.0, 1e7), min_size=1, max_size=60))
def test_whole_holding_sale_empties_the_ledger(units: list[float]) -> None:
    led = LotLedger()
    for k, u in enumerate(units):
        led.buy("X", D + pd.Timedelta(days=k), u, u + 1.0)
    held = led.holdings("X")
    sl = led.sell("X", held, held)
    assert led.lots["X"] == [] and abs(sum(s.units for s in sl) - held) <= REL_TOL * held
