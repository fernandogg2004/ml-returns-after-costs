"""Path-driver tests: annual tax, forced sale, terminal liquidation (simulator.md §3-4, §7.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.simulator.engine import Account, Costs, Decision
from project.simulator.market import MarketPath, build_path
from project.simulator.run import run_path
from project.simulator.tax import load_scale, savings_tax

SCALE = load_scale()
NO_COST = Costs(fee=0.0, plan_fee=0.0, half_spread=0.0)


def flat_then(
    months: int, jump_month: int, factor: float, assets: tuple[str, ...] = ("A",)
) -> MarketPath:
    """Price 1.0, multiplied by ``factor`` on the first day of ``jump_month``; 3 days per month."""
    src = pd.period_range("2010-01", periods=months, freq="M")
    days, rets = [], []
    for k, p in enumerate(src):
        for d in (4, 5, 6):
            days.append(pd.Timestamp(p.year, p.month, d))
            rets.append(factor - 1.0 if (k == jump_month and d == 4) else 0.0)
    df = pd.DataFrame({a: rets for a in assets}, index=pd.DatetimeIndex(days))
    return build_path(df, list(src), {a: 0.0 for a in assets})


def test_annual_gain_taxed_next_june_and_terminal_tax() -> None:
    path = flat_then(18, 3, 2.0)  # price doubles in path April 2000

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        if k == 0:
            return Decision(buys={"A": 1000.0})
        if k == 4:  # May 2000: sell 250 units bought at 1 at price 2 -> gain 250
            return Decision(sells={"A": 250.0})
        return Decision()

    res = run_path(path, decide, 1000.0, 0.0, NO_COST, SCALE)
    assert res.taxes[2000] == pytest.approx(savings_tax(250.0, SCALE))  # paid June 2001: 47.50
    # terminal (June 2001 is month 17): remaining 750 units at 2.0 realize gain 750 in 2001
    assert res.taxes[2001] == pytest.approx(savings_tax(750.0, SCALE))
    assert res.wealth_after_tax == pytest.approx(2000.0 - 47.5 - 142.5)  # = 1810
    assert res.forced_sales == 0 and not res.violation


def test_forced_sale_pays_tax_and_is_taxed_later() -> None:
    path = flat_then(30, 3, 2.0, assets=("A", "B"))

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        if k == 0:
            return Decision(buys={"A": 500.0, "B": 500.0})
        if k == 4:  # realize a 250 gain on A, then put all cash back into B
            return Decision(sells={"A": 250.0}, buys={"B": 500.0})
        return Decision()

    res = run_path(path, decide, 1000.0, 0.0, NO_COST, SCALE)
    assert res.forced_sales >= 1 and not res.violation  # June 2001: no cash for the 47.50 tax
    assert res.taxes[2000] == pytest.approx(savings_tax(250.0, SCALE))
    assert res.taxes[2001] > 0  # the forced sale of B (bought at 2.0, sold at 2.0) and A gains


def test_forced_sale_below_the_minimum_order_still_pays_the_tax() -> None:
    """Fee 0, shortfall 0.50: the forced sale is raised to the EUR 1 minimum order (it was
    dropped, leaving the tax underpaid by 0.50 and a false W <= 0 violation)."""
    path = flat_then(18, 3, 2.0)

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        if k == 0:
            return Decision(buys={"A": 1000.0})
        if k == 4:  # gain 250, tax 47.50 due June 2001
            return Decision(sells={"A": 250.0})
        if k == 5:  # leave 47.00 in cash
            return Decision(buys={"A": 453.0})
        return Decision()

    res = run_path(path, decide, 1000.0, 0.0, NO_COST, SCALE)
    assert res.forced_sales == 1 and not res.violation
    assert res.account is not None and res.account.dropped == 0
    assert res.wealth_after_tax == pytest.approx(2000.0 - 47.5 - 142.5)  # same as no shortfall


def test_terminal_liquidation_releases_open_two_month_deferral() -> None:
    src = pd.period_range("2010-01", periods=12, freq="M")
    days, rets = [], []
    for p in src:
        for d in (4, 5, 6):
            days.append(pd.Timestamp(p.year, p.month, d))
            rets.append(-0.2 if (p.month == 10 and d == 4) else 0.0)
    path = build_path(
        pd.DataFrame({"A": rets}, index=pd.DatetimeIndex(days)), list(src), {"A": 0.0}
    )

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        if k == 0:
            return Decision(buys={"A": 1000.0})
        if k == 10:  # Nov: sell at a 200 loss; Dec: buy back (window open at the path's end)
            return Decision(sells={"A": 1000.0})
        if k == 11:
            return Decision(buys={"A": 800.0})
        return Decision()

    res = run_path(path, decide, 1000.0, 0.0, NO_COST, SCALE)
    # The deferred -200 is released by the terminal sale in 2000: net result -200, no tax.
    assert res.taxes == {2000: 0.0} and res.wealth_after_tax == pytest.approx(800.0)


def test_nonpositive_terminal_wealth_is_reported() -> None:
    path = flat_then(2, 5, 1.0)
    huge = Costs(fee=5.0, plan_fee=0.0, half_spread=0.0)
    res = run_path(
        path,
        lambda k, a, p: Decision(buys={"A": 1.0}) if k == 0 else Decision(),
        6.0,
        0.0,
        huge,
        SCALE,
    )
    assert res.violation and res.wealth_after_tax <= 0
    assert np.isfinite(res.wealth_pre)


def test_record_hook_observes_each_month_and_changes_nothing() -> None:
    """diagnostics.md §4.3/§8: the hook sees holdings after month k's executions; with it, every
    output equals the run without it (so committed results are unaffected)."""
    path = flat_then(18, 3, 2.0)
    costs = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        if k == 0:
            return Decision(buys={"A": 1000.0})
        return Decision(sells={"A": 250.0}) if k == 4 else Decision(plan={"A": 50.0})

    seen: list[tuple[int, float, float]] = []

    def rec(k: int, a: Account, p: MarketPath) -> None:
        seen.append((k, a.lots.holdings("A"), a.cash))

    res = run_path(path, decide, 1000.0, 50.0, costs, SCALE, record=rec)
    ref = run_path(path, decide, 1000.0, 50.0, costs, SCALE)
    assert [k for k, _, _ in seen] == list(range(18))
    assert seen[4][1] == pytest.approx(seen[3][1] - 250.0)  # month 4 sells, no plan
    assert seen[5][1] == pytest.approx(seen[4][1] + 50.0 / (2.0 * 1.001), abs=1e-4)  # 4 dp
    assert (res.wealth_after_tax, res.taxes, res.monthly_wealth, res.forced_sales) == (
        ref.wealth_after_tax, ref.taxes, ref.monthly_wealth, ref.forced_sales)  # fmt: skip
