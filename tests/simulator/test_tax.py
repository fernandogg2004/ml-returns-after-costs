"""Savings scale and art. 49 liquidation (tax_scope.md §4, §6, §7: C8, C9, C10)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from project.simulator.tax import Carry, liquidate, load_scale, savings_tax

SCALE = load_scale()


def test_scale_from_config_and_case_c9() -> None:
    assert SCALE[0] == (0.0, 6000.0, 0.19) and SCALE[-1] == (300000.0, None, 0.30)
    assert savings_tax(60_000, SCALE) == pytest.approx(12_680.0)  # C9
    assert savings_tax(198, SCALE) == pytest.approx(37.62)  # C1
    assert savings_tax(-5, SCALE) == 0.0


@given(st.floats(0.0, 2e6), st.floats(0.0, 1e5))
def test_scale_bounds_and_monotonicity(b: float, extra: float) -> None:
    t = savings_tax(b, SCALE)
    assert 0.19 * b - 1e-6 <= t <= 0.30 * b + 1e-6
    assert savings_tax(b + extra, SCALE) >= t - 1e-9


def test_case_c8_carryforward_used_in_following_years() -> None:
    y1 = liquidate(2001, 0.0, -1000.0, [], SCALE)
    assert y1.base == 0 and y1.carryforwards == [Carry(2001, "b", -1000.0)]
    y2 = liquidate(2002, 0.0, 600.0, y1.carryforwards, SCALE)
    assert y2.base == 0 and y2.carryforwards == [Carry(2001, "b", -400.0)]
    y3 = liquidate(2003, 0.0, 600.0, y2.carryforwards, SCALE)
    assert y3.base == pytest.approx(200) and y3.tax == pytest.approx(38.0)


def test_case_c10_expiry_after_four_years() -> None:
    carries = liquidate(2001, 0.0, -1000.0, [], SCALE).carryforwards
    for year in range(2002, 2006):  # four years without gains: still alive
        carries = liquidate(year, 0.0, 0.0, carries, SCALE).carryforwards
    assert carries == [Carry(2001, "b", -1000.0)]
    y6 = liquidate(2006, 0.0, 500.0, carries, SCALE)  # 2006 - 2001 = 5 > 4: expired
    assert y6.expired == pytest.approx(1000.0) and y6.base == pytest.approx(500.0)


def test_cross_offset_limited_to_25_percent() -> None:
    r = liquidate(2001, 400.0, -1000.0, [], SCALE)  # capital income 400, net losses 1000
    assert r.base == pytest.approx(300.0)  # 25% of 400 offset
    assert r.carryforwards == [Carry(2001, "b", -900.0)]
    r2 = liquidate(2002, 400.0, 0.0, [Carry(2001, "b", -900.0)], SCALE)
    assert r2.base == pytest.approx(300.0) and r2.used == pytest.approx(100.0)
