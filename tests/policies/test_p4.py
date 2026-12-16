"""P4 wrapper tests (policies.md §6, §11.3-11.4): tax-state extraction, simulator run, info set."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import project.policies.p4 as p4mod
from project.policies.miqp import P4Params, solve_p4
from project.policies.p4 import P4, bucket_lots, carry_available, loss_sale_since
from project.policies.rules import P2
from project.simulator.engine import Account, Costs, execute_month
from project.simulator.lots import LotLedger
from project.simulator.run import run_path
from project.simulator.tax import load_scale
from project.simulator.two_month import Trade
from tests.policies.test_rules import ASSETS, daily, path_of, signals

SCALE = load_scale()


def test_carryforward_chain_by_hand() -> None:
    """2000: -500 (carried 4 years); 2001: +200 uses 200 of it; 2005: the rest has expired."""
    res = {2000: -500.0, 2001: 200.0, 2002: 0.0, 2003: 0.0, 2004: 0.0}
    assert carry_available(res, 2001, SCALE) == pytest.approx(500.0)
    assert carry_available(res, 2002, SCALE) == pytest.approx(300.0)
    assert carry_available(res, 2004, SCALE) == pytest.approx(300.0)
    assert carry_available(res, 2005, SCALE) == pytest.approx(0.0)
    assert carry_available({}, 2010, SCALE) == 0.0


def test_loss_sale_detection_by_date() -> None:
    d = pd.Timestamp("2010-03-01")
    trades = [
        Trade(0, pd.Timestamp("2010-01-04"), "buy", 10, 20.0, 1.0),  # cost 21
        Trade(1, d, "sell", 10, 15.0, 1.0),  # net 14: loss of 7
    ]
    assert loss_sale_since(trades, d) and not loss_sale_since(trades, d + pd.Timedelta(days=1))
    gain = [trades[0], Trade(1, d, "sell", 10, 30.0, 1.0)]
    assert not loss_sale_since(gain, d)


def run_p4(seed: int, months: int) -> tuple[P4, object]:
    rng = np.random.default_rng(seed)
    path, sig = path_of(daily(rng, months, ASSETS, 0.02)), signals(rng, months)
    mu = rng.normal(0, 0.01, (months, len(ASSETS)))
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
    pol = P4(sig, mu, 5.0, 1000.0, 100.0, c, SCALE)
    return pol, run_path(path, pol, 1000.0, 100.0, c, SCALE)


def test_p4_runs_on_the_simulator() -> None:
    pol, res = run_p4(11, 8)
    acct = res.account  # type: ignore[attr-defined]
    assert acct is not None and acct.plan_skips == 0 and acct.cash >= 0
    assert all(s.status in ("optimal", "gaplimit") for s in pol.solves) and len(pol.solves) == 8
    first = pol.solves[0]
    assert first.plan.sum() <= 100.0 + 1e-6  # month 0: plans only from a, C0 by regular orders
    assert first.buys.sum() + 1.0 * (first.buys > 0).sum() <= 1100.0 + 1e-6


def test_p4_decision_at_k_ignores_month_k_returns() -> None:
    rng = np.random.default_rng(12)
    df = daily(rng, 4, ASSETS, 0.02)
    sig, mu = signals(rng, 4), rng.normal(0, 0.01, (4, len(ASSETS)))
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
    pol = P4(sig, mu, 5.0, 1000.0, 100.0, c, SCALE)
    base, acct = path_of(df), Account()
    for k in range(2):
        execute_month(acct, base, k, pol(k, acct, base), (1000.0 if k == 0 else 0) + 100.0, c)
    shocked = df.copy()
    month2 = pd.DatetimeIndex(df.index).to_period("M") == pd.Period("2005-03", "M")
    shocked.loc[month2] = shocked.loc[month2] * 5 - 0.02
    assert pol(2, acct, base) == pol(2, acct, path_of(shocked))


@given(
    st.lists(st.tuples(st.floats(0.01, 50), st.floats(1, 100)), min_size=1, max_size=150),
    st.integers(1, 8),
)
def test_buckets_preserve_totals_order_and_whole_bucket_results(
    lots: list[tuple[float, float]], l_max: int
) -> None:
    b = bucket_lots(lots, l_max)
    assert len(b) <= l_max
    assert sum(u for u, _ in b) == pytest.approx(sum(u for u, _ in lots))
    assert sum(u * c for u, c in b) == pytest.approx(sum(u * c for u, c in lots))
    led = LotLedger()  # selling exactly the first bucket from the exact lots realizes the same
    for u, c in lots:
        led.buy("x", pd.Timestamp("2010-01-04"), u, u * c)
    u0, c0 = b[0]
    res = sum(sl.result for sl in led.sell("x", u0, u0 * 10.0))
    assert res == pytest.approx(u0 * (10.0 - c0), rel=1e-9, abs=1e-9)


def test_solver_reports_no_solution_instead_of_crashing() -> None:
    from tests.policies.test_miqp import inputs

    x = replace(inputs(np.random.default_rng(1), 3), plan_budget=-10.0)  # plans cannot be < 0
    sol = solve_p4(x, P4Params())
    assert not sol.found and np.isnan(sol.objective) and (sol.plan == 0).all()


def test_wrapper_falls_back_to_p2_when_no_solution(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(13)
    path, sig = path_of(daily(rng, 3, ASSETS, 0.02)), signals(rng, 3)
    c = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
    pol = P4(sig, rng.normal(0, 0.01, (3, 4)), 5.0, 1000.0, 100.0, c, SCALE)
    monkeypatch.setattr(p4mod, "solve_p4", lambda x, prm: replace(solve_p4(x, prm), found=False))
    acct = Account()
    assert pol(0, acct, path) == P2(sig, 1000.0, 100.0, c)(0, acct, path)
    assert pol.fallbacks == [0]
