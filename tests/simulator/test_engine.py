"""Execution-engine tests (simulator.md §3-4)."""

from __future__ import annotations

import pandas as pd
import pytest

from project.simulator.engine import Account, Costs, Decision, execute_month
from project.simulator.market import MarketPath, build_path
from project.simulator.two_month import replay


def path_two_months(prices: list[float]) -> MarketPath:
    """Asset A with a given daily return path over May and June 2012 (3 days each)."""
    days = ["2012-05-01", "2012-05-02", "2012-05-03", "2012-06-01", "2012-06-04", "2012-06-05"]
    rets = [prices[0] - 1.0] + [prices[i] / prices[i - 1] - 1.0 for i in range(1, len(prices))]
    d = pd.DataFrame({"A": rets}, index=pd.DatetimeIndex(pd.to_datetime(days)))
    return build_path(d, [pd.Period("2012-05", "M"), pd.Period("2012-06", "M")], {"A": 0.0})


C = Costs(fee=1.0, plan_fee=0.0, half_spread=0.01)


def test_buy_and_sell_accounting_with_fee_and_spread() -> None:
    path = path_two_months([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    acct = Account()
    execute_month(acct, path, 0, Decision(buys={"A": 101.0}), 102.0, C)
    units = 101.0 / 1.01  # spend 101 at 1.0 x 1.01
    assert acct.lots.holdings("A") == pytest.approx(units) and acct.cash == pytest.approx(0.0)
    execute_month(acct, path, 1, Decision(sells={"A": units}), 0.0, C)
    assert acct.cash == pytest.approx(units * 2.0 * 0.99 - 1.0)
    assert acct.fees == pytest.approx(2.0)
    assert acct.spread_cost == pytest.approx(units * 0.01 + units * 2.0 * 0.01)
    res = replay(acct.log["A"])  # gain = (198 - 1) - (101 + 1)
    assert res[2000] == pytest.approx(units * 2.0 * 0.99 - 1.0 - 102.0)


def test_sells_fund_same_day_buys_and_trimming() -> None:
    path = path_two_months([1.0] * 6)
    acct = Account()
    execute_month(acct, path, 0, Decision(buys={"A": 50.0}), 51.0, Costs(half_spread=0.0))
    d = Decision(sells={"A": 50.0}, buys={"A": 500.0})
    execute_month(acct, path, 1, d, 0.0, Costs(half_spread=0.0))
    # proceeds 50 - 1 = 49; the 500 buy is trimmed to 49 - 1 = 48
    assert acct.lots.holdings("A") == pytest.approx(48.0) and acct.cash == pytest.approx(0.0)


def test_sub_euro_orders_dropped_and_plan_all_or_nothing() -> None:
    path = path_two_months([1.0] * 6)
    acct = Account()
    execute_month(acct, path, 0, Decision(buys={"A": 0.5}), 10.0, C)
    assert acct.dropped == 1 and acct.cash == pytest.approx(10.0)
    execute_month(acct, path, 1, Decision(plan={"A": 50.0}), 0.0, C)  # needs 50, has 10
    assert acct.plan_skips == 1 and acct.lots.holdings("A") == 0.0


def test_plan_units_floored_to_four_decimals_and_plan_fee() -> None:
    path = path_two_months([3.0] * 6)
    acct = Account()
    # The instalment (100) plus F_plan (1) needs 101 of cash: with 100 the whole plan is skipped.
    execute_month(acct, path, 0, Decision(plan={"A": 100.0}), 100.0, Costs(plan_fee=1.0))
    assert acct.plan_skips == 1
    execute_month(acct, path, 1, Decision(plan={"A": 100.0}), 1.0, Costs(plan_fee=1.0))
    assert acct.lots.holdings("A") == 33.3333  # 100 / 3 = 33.3333... floored to 4 decimals
    assert acct.fees == pytest.approx(1.0)
    assert acct.cash == pytest.approx(101.0 - 33.3333 * 3.0 - 1.0)


def test_sale_that_cannot_cover_its_fee_is_dropped() -> None:
    """Regression (found in batch 5b(e)): proceeds below the fee with no cash made cash negative."""
    path = path_two_months([1.0] * 6)
    acct = Account()
    execute_month(acct, path, 0, Decision(buys={"A": 1.0}), 1.0, Costs(fee=0.0))  # 1 unit, cash 0
    execute_month(acct, path, 1, Decision(sells={"A": 1.0}), 0.0, Costs(fee=5.0))
    assert acct.dropped == 1 and acct.cash == 0.0 and acct.lots.holdings("A") == pytest.approx(1.0)


def test_regular_buys_keep_the_plan_reserve() -> None:
    """S-1 (simulator.md §2, step 3): a regular buy larger than the free cash is trimmed so the
    month's plan still executes; without S-1 the buy would take the plan's cash and skip it."""
    path = path_two_months([1.0] * 6)
    acct = Account()
    d = Decision(buys={"A": 80.0}, plan={"A": 50.0})
    execute_month(acct, path, 0, d, 100.0, Costs(fee=1.0, half_spread=0.0))
    # free cash 100 - 50 reserve = 50 -> the buy spends 50 - 1 fee = 49; the plan buys 50
    assert acct.plan_skips == 0
    assert acct.lots.holdings("A") == pytest.approx(49.0 + 50.0)
    assert acct.cash == pytest.approx(0.0)
