"""P0-P2 on the simulator (policies.md §11.3): identities, invariants, information set."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.policies.rules import P0, P1, P2, P3, Signals, plan_allocation
from project.simulator.engine import Account, Costs, Decision, execute_month
from project.simulator.market import MarketPath, build_path
from project.simulator.run import run_path
from project.simulator.tax import load_scale

SCALE = load_scale()
ASSETS = ["A", "B", "C", "D"]


def daily(
    rng: np.random.Generator, months: int, cols: list[str], vol: float, mean: float = 0.0003
) -> pd.DataFrame:
    src = pd.period_range("2005-01", periods=months, freq="M")
    days = [d for p in src for d in pd.bdate_range(p.start_time, p.end_time)]
    return pd.DataFrame(rng.normal(mean, vol, (len(days), len(cols))), pd.DatetimeIndex(days), cols)


def path_of(df: pd.DataFrame) -> MarketPath:
    src = list(pd.DatetimeIndex(df.index).to_period("M").unique())
    return build_path(df, src, {c: 0.0 for c in df.columns})


def signals(rng: np.random.Generator, months: int) -> Signals:
    u, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    sig = 1e-3 * (u * np.array([1.0, 2.0, 3.0, 5.0])) @ u.T
    w = rng.dirichlet(np.ones(4), size=months)
    return Signals(ASSETS, w, np.repeat(sig[None], months, axis=0))


class Recorder:
    def __init__(self, policy: Callable[[int, Account, MarketPath], Decision]) -> None:
        self.policy = policy
        self.decisions: list[Decision] = []

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        d = self.policy(k, acct, path)
        self.decisions.append(d)
        return d


def test_p0_frictionless_identity() -> None:
    path = path_of(daily(np.random.default_rng(0), 12, ["_MKT"], 0.01))
    res = run_path(path, P0(50.0, 100.0), 50.0, 100.0, Costs(0.0, 0.0, 0.0), SCALE, tax_on=False)
    p = path.prices[:, 0]
    plan = [math.floor(100.0 / p[d] * 1e4) / 1e4 for d in path.plan_day]
    expected = 50.0 / p[path.first_day[0]] * p[-1] + sum(plan) * p[-1]
    expected += sum(100.0 - u * p[d] for u, d in zip(plan, path.plan_day, strict=True))
    assert res.wealth_after_tax == pytest.approx(expected, rel=1e-12)


def test_p1_reaches_target_exactly_when_prices_are_flat() -> None:
    path = path_of(daily(np.random.default_rng(1), 3, ASSETS, 0.0, 0.0))  # every price is 1.0
    sig = signals(np.random.default_rng(2), 3)
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
    rec, acct = Recorder(P1(sig, 1000.0, 100.0, c)), Account()
    execute_month(acct, path, 0, rec(0, acct, path), 1100.0, c)
    v = np.array([acct.lots.holdings(a) for a in ASSETS])  # mid value at price 1
    assert v / v.sum() == pytest.approx(sig.w_star[0], abs=1e-9)
    assert acct.cash == pytest.approx(0.0, abs=1e-9) and acct.fees == 4.0
    assert all(not d.plan for d in rec.decisions)  # P1 never uses plans


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10**6), st.sampled_from([0.0, 1.0]))
def test_p2_never_sells_never_skips_and_spends_its_budget(seed: int, plan_fee: float) -> None:
    rng = np.random.default_rng(seed)
    months = int(rng.integers(3, 18))
    path, sig = path_of(daily(rng, months, ASSETS, 0.015)), signals(rng, months)
    c = Costs(fee=1.0, plan_fee=plan_fee, half_spread=0.0005)
    rec = Recorder(P2(sig, 500.0, 100.0, c))
    cash_before: list[float] = []

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        cash_before.append(acct.cash)
        return rec(k, acct, p)

    res = run_path(path, decide, 500.0, 100.0, c, SCALE)
    acct = res.account
    assert acct is not None and acct.plan_skips == 0
    sells = [t for log in acct.log.values() for t in log if t.side == "sell"]
    assert all(t.date == path.dates[path.last_day[-1]] for t in sells)  # terminal only
    for d, cash in zip(rec.decisions, cash_before, strict=True):
        assert not d.sells
        spent = sum(d.plan.values()) + plan_fee * len(d.plan)
        assert spent == pytest.approx(cash + 100.0, abs=1e-8) or spent < 1.0 + plan_fee


def test_plan_allocation_water_filling_and_minimum_instalment() -> None:
    d = np.array([60.0, 30.0, 10.0, -5.0])
    b = plan_allocation(np.eye(4), d, 70.0, 0.0)
    assert b == pytest.approx([50.0, 20.0, 0.0, 0.0])  # nu = 10: max(0, d - 10) sums to 70
    b = plan_allocation(np.eye(3), np.array([50.0, 0.4, 0.3]), 50.6, 0.0)
    assert b == pytest.approx([50.6, 0.0, 0.0]) and (b[b > 0] >= 1).all()  # sub-EUR removed
    b = plan_allocation(np.eye(2), np.array([30.0, 30.0]), 40.0, 1.0)
    assert b == pytest.approx([19.0, 19.0])  # 40 - 2 plan fees, split evenly


@pytest.mark.parametrize("which", ["P1", "P2", "P3"])
def test_decision_at_k_ignores_month_k_returns(which: str) -> None:
    rng = np.random.default_rng(3)
    df = daily(rng, 4, ASSETS, 0.01)
    sig, c = signals(rng, 4), Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
    pols: dict[str, Callable[[int, Account, MarketPath], Decision]] = {
        "P1": P1(sig, 1000.0, 100.0, c),
        "P2": P2(sig, 1000.0, 100.0, c),
        "P3": P3(sig, 1000.0, 100.0, c, 0.02),
    }
    pol = pols[which]
    base = path_of(df)
    acct = Account()
    for k in range(2):
        execute_month(acct, base, k, pol(k, acct, base), (1000.0 if k == 0 else 0) + 100.0, c)
    shocked = df.copy()
    month2 = pd.DatetimeIndex(df.index).to_period("M") == pd.Period("2005-03", "M")
    shocked.loc[month2] = shocked.loc[month2] * 5 - 0.02  # change every return of month k = 2
    assert pol(2, acct, base) == pol(2, acct, path_of(shocked))


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 10**6))
def test_p3_with_infinite_band_is_p2_path_by_path(seed: int) -> None:
    rng = np.random.default_rng(seed)
    months = int(rng.integers(3, 15))
    path, sig = path_of(daily(rng, months, ASSETS, 0.015)), signals(rng, months)
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.0005)
    r2, r3 = Recorder(P2(sig, 500.0, 100.0, c)), Recorder(P3(sig, 500.0, 100.0, c, math.inf))
    a2 = run_path(path, r2, 500.0, 100.0, c, SCALE)
    a3 = run_path(path, r3, 500.0, 100.0, c, SCALE)
    assert r2.decisions == r3.decisions and a2.wealth_after_tax == a3.wealth_after_tax


def test_p3_trades_only_outside_the_band_and_self_finances() -> None:
    """Flat prices at 1; holdings (60, 20, 15, 5) + cash 0 + a = 100 -> W = 200, so
    w = (0.30, 0.10, 0.075, 0.025) vs w* = 0.25 each: gaps +0.05, -0.15, -0.175, -0.225."""
    path = path_of(daily(np.random.default_rng(4), 3, ASSETS, 0.0, 0.0))
    sig = Signals(ASSETS, np.full((3, 4), 0.25), np.repeat(1e-3 * np.eye(4)[None], 3, axis=0))
    acct = Account()
    for x, u in zip(ASSETS, [60.0, 20.0, 15.0, 5.0], strict=True):
        acct.lots.buy(x, path.dates[0], u, u)
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.0)
    d = P3(sig, 0.0, 100.0, c, 0.10)(1, acct, path)
    assert d.sells == {}  # A is over by 0.05 < delta: no sale; nothing funds the buys
    assert d.buys == {} and sum(d.plan.values()) == pytest.approx(100.0)
    d = P3(sig, 0.0, 100.0, c, 0.04)(1, acct, path)
    assert d.sells == {"A": pytest.approx(10.0)}  # 60 -> 0.25 * 200 = 50
    # proceeds 10 - 1 fee = 9; needs B 30, C 35, D 45 (110) and 3 fees -> scale (9 - 3) / 110
    assert sum(d.buys.values()) + 3 * c.fee == pytest.approx(9.0)
    assert d.buys["D"] / d.buys["B"] == pytest.approx(45 / 30)
