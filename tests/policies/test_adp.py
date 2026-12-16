"""P5 (adp.md Part B): checks V4, V5 and V7."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.policies.adp import (
    CANDIDATES,
    P5,
    candidate_trades,
    deferral_cost,
    year_results_sold,
)
from project.policies.p4 import carry_available, year_results
from project.policies.rules import P0, P2, P3, Signals, decision_day
from project.simulator.engine import Account, Costs, Decision
from project.simulator.lots import LotLedger
from project.simulator.market import MarketPath, build_path
from project.simulator.run import run_path
from project.simulator.tax import Brackets, load_scale, savings_tax

SCALE, ASSETS = load_scale(), ["A", "B", "C", "D"]
COSTS = Costs(fee=1.0, plan_fee=0.0, half_spread=0.001)
B = tuple(0.8**j for j in range(25))


def daily(seed: int, months: int, vol: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    src = pd.period_range("2005-01", periods=months, freq="M")
    days = [d for p in src for d in pd.bdate_range(p.start_time, p.end_time)]
    return pd.DataFrame(
        rng.normal(0.0004, vol, (len(days), 4)), index=pd.DatetimeIndex(days), columns=ASSETS
    )


def path_of(df: pd.DataFrame) -> MarketPath:
    src = list(pd.DatetimeIndex(df.index).to_period("M").unique())
    return build_path(df, src, dict.fromkeys(df.columns, 0.0))


def signals(seed: int, months: int) -> tuple[Signals, np.ndarray]:
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    s = 1e-3 * (u * np.array([1.0, 2.0, 3.0, 5.0])) @ u.T
    w = rng.dirichlet(np.ones(4), size=months)
    return Signals(ASSETS, w, np.repeat(s[None], months, axis=0)), rng.normal(0, 0.02, (months, 4))


def policy(sig: Signals, mu: np.ndarray, c0: float, h: int, costs: Costs = COSTS) -> P5:
    return P5(sig, mu, 5.0, c0, 100.0, costs, SCALE, h, B)


class Spy:
    """Runs P5 and hands (k, account, path) of every later month to a check."""

    def __init__(self, pol: P5) -> None:
        self.pol, self.log = pol, []  # type: ignore[var-annotated]

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        d = self.pol(k, acct, path)
        if k > 0 and self.pol.h > 0:
            self.check(k, acct, path, d)
        return d

    def check(self, k: int, acct: Account, path: MarketPath, d: Decision) -> None:
        """Scalar recomputation of every score, one candidate at a time."""
        p, day = self.pol, decision_day(path, k)
        f, s = p.costs.fee, p.costs.half_spread
        px = [path.price(day, x) for x in ASSETS]
        v = [acct.lots.holdings(x) * q for x, q in zip(ASSETS, px, strict=True)]
        tot, w = sum(v) + acct.cash + p.a, p.sig.w_star[k]
        start = path.dates[int(path.first_day[k])]
        res = year_results(acct, p.readings)
        base = res.get(start.year, 0.0) - carry_available(res, start.year, SCALE)
        left = path.n_months - k
        h = min(p.h, left)
        lam = deferral_cost(left, 0.19, 0.005)

        def result(i: int, eur: float) -> tuple[float, float]:
            led = LotLedger()
            for lot in acct.lots.lots[ASSETS[i]]:
                led.buy("x", lot.date, lot.units, lot.units * lot.unit_cost)
            units = min(eur / px[i], led.holdings("x"))
            sl = led.sell("x", units, units * px[i] * (1 - s) - f)
            recent = any(
                t.side == "buy" and t.date >= start - pd.DateOffset(months=2)
                for t in acct.log[ASSETS[i]]
            )
            pre = [z.result + f * z.units / units for z in sl]  # the fee is charged once, below
            kept = [max(r, 0.0) for r in pre] if recent else pre
            return sum(pre) - f, sum(kept) - f

        best = []
        for ds, db, filt in CANDIDATES:
            post, cost, gains, n_orders, cash = list(v), 0.0, 0.0, 0, 0.0
            for i in range(4):
                over = v[i] - w[i] * tot
                if v[i] / tot - w[i] > ds and over >= 1:
                    raw, kept = result(i, over)
                    if filt and raw > 0:
                        continue
                    post[i] -= over
                    cost += f + s * over
                    cash += over * (1 - s) - f
                    gains += kept
                    n_orders += 1
            needs = {
                i: w[i] * tot - v[i]
                for i in range(4)
                if w[i] - v[i] / tot > db and w[i] * tot - v[i] >= 1
            }
            if needs:
                room = max(cash - f * len(needs), 0.0)
                sc = min(1.0, room / (sum(needs.values()) * (1 + s)))
                for i, m in needs.items():
                    if m * (1 + s) * sc >= 1:
                        post[i] += m * sc
                        cost += f + s * m * sc
                        n_orders += 1
                        cash -= m * (1 + s) * sc + f
            idle = max(cash, 0.0)  # D-015: invested at w* by the next plan
            held = np.array(post) + idle * w
            x = held / held.sum()
            q = sum(B[:h]) * float(p.mu[k] @ x) - h * 2.5 * float(x @ p.sig.sigma[k] @ x)
            tax = savings_tax(base + gains, SCALE) - savings_tax(base, SCALE)
            best.append(tot * q - cost - 0.005 * idle - lam * tax)
        got, _ = p.scores(k, acct, path)
        np.testing.assert_allclose(got, best, rtol=1e-9, atol=1e-7)
        assert got[p.chosen[-1]] == got.max()
        self.log.append(p.chosen[-1])


def test_zero_horizon_is_p2() -> None:
    path, (sig, mu) = path_of(daily(0, 24)), signals(1, 24)
    for c0 in (50.0, 5000.0):
        a = run_path(path, policy(sig, mu, c0, 0), c0, 100.0, COSTS, SCALE)
        b = run_path(path, P2(sig, c0, 100.0, COSTS), c0, 100.0, COSTS, SCALE)
        assert a.wealth_after_tax == b.wealth_after_tax


@pytest.mark.parametrize(("seed", "c0", "h"), [(0, 5000.0, 3), (1, 50_000.0, 12), (2, 300.0, 24)])
def test_scores_match_a_scalar_recomputation(seed: int, c0: float, h: int) -> None:
    sig, mu = signals(seed + 10, 30)
    spy = Spy(policy(sig, mu, c0, h))
    res = run_path(path_of(daily(seed, 30)), spy, c0, 100.0, COSTS, SCALE)
    assert len(spy.log) == 29 and not res.violation
    if c0 > 1000:
        assert any(d > 0 for d in spy.log)  # the check covered months with trades


@settings(max_examples=60, deadline=None)
@given(
    v=st.lists(st.floats(0, 1e4), min_size=4, max_size=4),
    cash=st.floats(0, 100),
    seed=st.integers(0, 999),
)
def test_equal_widths_without_filter_are_p3(v: list[float], cash: float, seed: int) -> None:
    sig, _ = signals(seed, 2)
    path = path_of(daily(3, 2))
    day = decision_day(path, 1)
    acct = Account(cash=cash)
    for x, e in zip(ASSETS, v, strict=True):
        if e > 1:
            acct.lots.buy(x, path.dates[0], e / path.price(day, x), e)
    held = np.array([acct.lots.holdings(x) * path.price(day, x) for x in ASSETS])
    tot = float(held.sum() + cash + 100.0)
    tr = candidate_trades(held, tot, sig.w_star[1], np.zeros(4, dtype=bool), COSTS)
    for i, (ds, db, filt) in enumerate(CANDIDATES):
        if ds != db or filt or ds == np.inf:
            continue
        ref = P3(sig, 0.0, 100.0, COSTS, ds)(1, acct, path)
        got_s = {x: m for x, m in zip(ASSETS, tr.sell_mid[i], strict=True) if m > 0}
        got_b = {x: e for x, e in zip(ASSETS, tr.buy_eur[i], strict=True) if e > 0}
        assert got_s == pytest.approx({x: u * path.price(day, x) for x, u in ref.sells.items()})
        assert got_b == pytest.approx(ref.buys)


def test_no_trade_when_benefit_is_below_one_fee() -> None:  # Proposition 7
    sig, mu = signals(4, 12)
    flat = Signals(ASSETS, sig.w_star, sig.sigma * 1e-6)
    pol = policy(flat, mu * 1e-6, 1000.0, 6)  # every bracket gain is below 1e-5 x W < F
    run_path(path_of(daily(5, 12)), pol, 1000.0, 100.0, Costs(1.0, 0.0, 0.0), SCALE)
    # dT >= 0 can fail only with a same-year gain to offset, and there is no sale to create one
    assert pol.chosen == [0] * 11


def test_decision_does_not_see_the_future() -> None:  # V7
    sig, mu = signals(6, 24)
    df = daily(7, 24)
    path = path_of(df)
    k = 12
    cut = decision_day(path, k) + 1  # by row: path dates are re-based to 2000
    other = df.copy()
    other.iloc[cut:] = daily(99, 24).iloc[cut:]
    seen: list[list[Decision]] = []
    for data in (df, other):
        pol = policy(sig, mu, 20_000.0, 6)
        out: list[Decision] = []

        def rec(j: int, acct: Account, p: MarketPath, pol: P5 = pol,
                out: list[Decision] = out) -> Decision:  # fmt: skip
            out.append(pol(j, acct, p))
            return out[-1]

        run_path(path_of(data), rec, 20_000.0, 100.0, COSTS, SCALE)
        seen.append(out)
    assert seen[0][: k + 1] == seen[1][: k + 1]
    assert seen[0][k + 1 :] != seen[1][k + 1 :]  # the perturbation does reach later months


def test_deferral_cost_matches_the_simulator() -> None:  # V4, Proposition 6
    """Hold 24 months, against liquidating after 12 (tax paid at once) and buying back."""
    rate, free = 0.0005, Costs(0.0, 0.0, 0.0)
    flat: Brackets = [(0.0, None, 0.19)]
    src = pd.period_range("2005-01", periods=24, freq="M")
    days = pd.DatetimeIndex([d for p in src for d in pd.bdate_range(p.start_time, p.end_time)])
    df = pd.DataFrame(rate, index=days, columns=["_MKT"])
    first = np.array([i == 0 or days[i].month != days[i - 1].month for i in range(len(days))])
    df.loc[first] = 0.0  # no return on a month's first day: selling and buying back miss nothing

    def part(lo: int, hi: int) -> pd.DataFrame:
        per = days.to_period("M")
        return df[(per >= src[lo]) & (per < (src[hi - 1] + 1))]

    c0 = 10_000.0
    hold = run_path(path_of(df), P0(c0, 0.0), c0, 0.0, free, flat)
    h1 = run_path(path_of(part(0, 12)), P0(c0, 0.0), c0, 0.0, free, flat)
    mid = h1.wealth_after_tax
    h2 = run_path(path_of(part(12, 24)), P0(mid, 0.0), mid, 0.0, free, flat)
    tax = 0.19 * (h1.wealth_pre - c0)
    g = h2.wealth_pre / mid
    gap = hold.wealth_after_tax - h2.wealth_after_tax
    assert gap == pytest.approx(tax * (1 - 0.19) * (g - 1), rel=1e-6)
    assert deferral_cost(12, 0.19, g ** (1 / 12) - 1) == pytest.approx(gap / g / tax, rel=1e-6)


def test_skipping_never_sold_assets_changes_nothing() -> None:
    sig, mu = signals(8, 24)
    res = run_path(path_of(daily(9, 24)), policy(sig, mu, 30_000.0, 12), 30_000.0, 100.0, COSTS,
                   SCALE)  # fmt: skip
    assert res.account is not None
    a, b = (f(res.account, ("a", "a", "a")) for f in (year_results, year_results_sold))
    assert {y: v for y, v in a.items() if v != 0} == {y: v for y, v in b.items() if v != 0}


def test_cached_replays_do_not_change_the_path() -> None:
    class NoCache(P5):
        def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
            self.replays.clear()
            return P5.__call__(self, k, acct, path)

    sig, mu = signals(8, 36)
    path = path_of(daily(9, 36))
    args = (sig, mu, 5.0, 30_000.0, 100.0, COSTS, SCALE, 12, B)
    a, b = (run_path(path, cls(*args), 30_000.0, 100.0, COSTS, SCALE) for cls in (P5, NoCache))
    assert a.account is not None and b.account is not None
    assert a.wealth_after_tax == b.wealth_after_tax and a.account.log == b.account.log


def test_unspent_proceeds_are_scored_as_next_months_plan() -> None:  # D-015
    """Everything in A, w* = 0.2 in five others: buy width 0.25 leaves the account in cash."""
    names = list("ABCDEF")
    src = pd.bdate_range("2005-01-01", "2006-12-31")
    df = pd.DataFrame(0.0, index=src, columns=names)
    path, acct = path_of(df), Account()
    acct.lots.buy("A", path.dates[0], 10_000.0, 10_000.0)
    w = np.tile([0.0, 0.2, 0.2, 0.2, 0.2, 0.2], (24, 1))
    sig = Signals(names, w, np.repeat(1e-3 * np.eye(6)[None], 24, axis=0))
    pol = P5(sig, np.zeros((24, 6)), 5.0, 0.0, 100.0, COSTS, SCALE, 6, B)
    score, tr = pol.scores(1, acct, path)
    cash, full = CANDIDATES.index((0.25, 0.25, False)), CANDIDATES.index((0.25, 0.10, False))
    assert np.isfinite(score).all()  # was 0/0 before D-015
    assert tr.v_post[cash].sum() == 0 and tr.idle[cash] == pytest.approx(9_989.0)
    assert tr.idle[full] == pytest.approx(0.0, abs=1e-9) and tr.orders[full] == 6
    # both end at w*: the full trade pays five more fees and spreads, the other a month of growth
    extra = tr.cost[full] - tr.cost[cash]
    assert score[cash] - score[full] == pytest.approx(extra - 0.005 * tr.idle[cash])


def test_horizon_needs_enough_persistence_terms() -> None:
    sig, mu = signals(0, 2)
    with pytest.raises(ValueError, match="len"):
        replace(policy(sig, mu, 50.0, 1), h=26)
