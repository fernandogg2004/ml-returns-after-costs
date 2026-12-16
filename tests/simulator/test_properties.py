"""Simulator acceptance tests (simulator.md §7.2, §7.3, §7.5): frictionless identity, invariants on
random paths and policies, determinism."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from project.simulator.engine import Account, Costs, Decision
from project.simulator.market import MarketPath, build_path
from project.simulator.run import run_path
from project.simulator.tax import load_scale
from project.simulator.two_month import replay

SCALE = load_scale()


def random_path(rng: np.random.Generator, months: int, assets: tuple[str, ...]) -> MarketPath:
    src = pd.period_range("2005-01", periods=months, freq="M")
    days = [d for p in src for d in pd.bdate_range(p.start_time, p.end_time)]
    rets = rng.normal(0.0004, 0.012, (len(days), len(assets)))
    df = pd.DataFrame(rets, index=pd.DatetimeIndex(days), columns=list(assets))
    return build_path(df, list(src), {a: 0.0 for a in assets})


def test_frictionless_p0_matches_independent_compounding() -> None:
    """No fees, spread, TER or tax: P0 wealth = sum of units bought x final price, where units are
    computed directly from the price index (plan units floored to 4 decimals, as TR rounds)."""
    rng = np.random.default_rng(0)
    path = random_path(rng, 24, ("MKT",))
    c0, a = 50.0, 100.0

    def p0(k: int, acct: Account, p: MarketPath) -> Decision:
        return Decision(plan={"MKT": a}, buys={"MKT": c0} if k == 0 else {})

    res = run_path(path, p0, c0, a, Costs(0.0, 0.0, 0.0), SCALE, tax_on=False)
    prices = path.prices[:, 0]
    plan_units = [math.floor(a / prices[d] * 1e4) / 1e4 for d in path.plan_day]
    units = c0 / prices[path.first_day[0]] + sum(plan_units)
    # flooring leaves the unspent remainder of each instalment as cash
    leftover = sum(a - u * prices[d] for u, d in zip(plan_units, path.plan_day, strict=True))
    assert res.wealth_after_tax == pytest.approx(units * prices[-1] + leftover, rel=1e-12)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10**6))
def test_invariants_on_random_paths_and_policies(seed: int) -> None:
    rng = np.random.default_rng(seed)
    assets = ("A", "B")
    path = random_path(rng, int(rng.integers(6, 30)), assets)
    costs = Costs(
        fee=1.0, plan_fee=float(rng.choice([0.0, 1.0])), half_spread=float(rng.uniform(0, 0.003))
    )
    acts = rng.random((path.n_months, 4))

    def policy(k: int, acct: Account, p: MarketPath) -> Decision:
        u = acts[k]
        sells = {"A": acct.lots.holdings("A") * u[0]} if u[0] < 0.4 else {}
        buys = {"B": 300 * u[1]} if u[1] > 0.5 else {}
        return Decision(plan={"A": 60.0 * u[2], "B": 40.0 * u[3]}, sells=sells, buys=buys)

    res = run_path(path, policy, 500.0, 100.0, costs, SCALE)  # raises if cash < 0 anywhere
    acct = res.account
    assert acct is not None
    log = [t for trades in acct.log.values() for t in trades]
    bought = sum(t.gross + t.fee for t in log if t.side == "buy")
    sold = sum(t.gross - t.fee for t in log if t.side == "sell")
    taxes = sum(res.taxes.values())
    assume(not res.violation)  # on a violation the unpaid part of the tax is not charged
    # cash conservation: final cash = money in - spent + received - tax
    assert res.wealth_after_tax == pytest.approx(res.contributed - bought + sold - taxes, abs=1e-6)
    # everything sold at the end, so lots are empty and no deferral is left outstanding
    assert all(acct.lots.holdings(a) < 1e-9 for a in assets)
    recognized = sum(v for trades in acct.log.values() for y, v in replay(trades).items() if y >= 0)
    outstanding = sum(replay(trades).get(-1, 0.0) for trades in acct.log.values())
    assert outstanding == pytest.approx(0.0, abs=1e-9)
    assert recognized == pytest.approx(sold - bought, abs=1e-6)  # Proposition 2 at path level
    assert all(t >= 0 for t in res.taxes.values()) and acct.cash >= -1e-9


def test_determinism() -> None:
    rng = np.random.default_rng(5)
    path = random_path(rng, 18, ("A",))

    def pol(k: int, acct: Account, p: MarketPath) -> Decision:
        return Decision(buys={"A": 200.0}) if k % 4 == 0 else Decision(sells={"A": 1.0})

    r1 = run_path(path, pol, 1000.0, 100.0, Costs(), SCALE)
    r2 = run_path(path, pol, 1000.0, 100.0, Costs(), SCALE)
    assert r1.wealth_after_tax == r2.wealth_after_tax and r1.monthly_wealth == r2.monthly_wealth
    assert r1.taxes == r2.taxes
