"""P4 MIQP tests (policies.md §11.4): independent evaluator, grid brute force, tax, homogeneity."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from project.policies.miqp import P4Inputs, P4Params, P4Solution, scale_pieces, solve_p4
from project.policies.rules import plan_allocation
from project.simulator.engine import MIN_ORDER, Costs
from project.simulator.lots import LotLedger
from project.simulator.tax import load_scale, savings_tax

SCALE = load_scale()


def inputs(rng: np.random.Generator, n: int, **kw: object) -> P4Inputs:
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    base = dict(
        mu=rng.normal(0, 0.01, n),
        sigma=2e-3 * (u * np.linspace(1, 4, n)) @ u.T,
        gamma=5.0,
        prices=rng.uniform(5, 20, n),
        lots=[
            [(float(rng.uniform(1, 8)), float(rng.uniform(4, 25))) for _ in range(2)]
            for _ in range(n)
        ],
        cash=2.0,
        a=100.0,
        recent_buy=np.zeros(n, bool),
        recent_loss_sale=np.zeros(n, bool),
        ytd_result=0.0,
        carryforward=0.0,
        scale=SCALE,
        costs=Costs(1.0, 0.0, 0.001),
    )
    base.update(kw)
    return P4Inputs(**base)  # type: ignore[arg-type]


def evaluate(x: P4Inputs, sell: np.ndarray, plan: np.ndarray, buys: np.ndarray) -> float | None:
    """Objective of an order set computed from scratch (ledger FIFO, savings_tax); None if the
    orders violate a constraint of policies.md §6 by more than SCIP's tolerance (1e-6 * W EUR)."""
    s, F, Fp = x.costs.half_spread, x.costs.fee, x.costs.plan_fee
    held = np.array([sum(u for u, _ in lots) for lots in x.lots])
    vals = held * x.prices
    W = vals.sum() + x.cash + x.a
    tol = 1e-6 * W + 1e-9
    if (np.concatenate([sell, plan, buys]) < 0).any():
        return None
    n_s, n_r, n_p = (sell > 1e-12).sum(), (buys > 1e-12).sum(), (plan > 1e-12).sum()
    if (sell > held + tol).any() or ((sell > 1e-12) & ((buys > 1e-12) | (plan > 1e-12))).any():
        return None
    for amt in (sell * x.prices * (1 - s), plan, buys):
        if ((amt > 1e-12) & (amt < MIN_ORDER - tol)).any():
            return None
    proceeds = (sell * x.prices * (1 - s)).sum() - F * n_s
    spent = buys.sum() + F * n_r + plan.sum() + Fp * n_p
    cash_post = x.cash + x.a + proceeds - spent
    if not (-tol <= cash_post <= max(1.0, 0.001 * W) + tol):
        return None
    if plan.sum() + Fp * n_p > x.cash + x.a + tol:
        return None
    gains = 0.0
    for i in range(x.mu.size):
        if sell[i] <= 1e-12:
            continue
        led = LotLedger()
        for u, c in x.lots[i]:
            led.buy("a", None, u, u * c)  # type: ignore[arg-type]
        sl = led.sell("a", sell[i], sell[i] * x.prices[i] * (1 - s))  # gross; fee below
        res = [z.result for z in sl]
        if x.recent_buy[i]:
            res = [max(v, 0.0) for v in res]
        gains += sum(res) - F
    b0 = x.ytd_result - x.carryforward
    dtax = savings_tax(b0 + gains, SCALE) - savings_tax(b0, SCALE)
    w = (vals - sell * x.prices + (plan + buys) / (1 + s)) / W
    fees = F * (n_s + n_r) + Fp * n_p
    spread = s * ((sell * x.prices).sum() + (plan + buys).sum() / (1 + s))
    return float(x.mu @ w - x.gamma / 2 * w @ x.sigma @ w - (fees + spread + dtax) / W)


def check(sol: P4Solution, x: P4Inputs) -> float:
    val = evaluate(x, sol.sell_units, sol.plan, sol.buys)
    assert val is not None and sol.status in ("optimal", "gaplimit")
    # exact objective of the reported (clipped) orders; SCIP's 1e-6 tolerance in fractions of W
    assert val == pytest.approx(sol.objective, abs=1e-7)
    assert sol.objective <= sol.bound + 1e-9  # the dual bound bounds every feasible point
    return val


def test_scale_pieces_reproduce_the_scale() -> None:
    xs = np.linspace(0, 400_000, 2001)
    pieces = scale_pieces(SCALE)
    assert all(
        max(r * v - c for r, c in pieces) == pytest.approx(savings_tax(v, SCALE)) for v in xs
    )


@pytest.mark.parametrize("seed", range(6))
def test_objective_matches_independent_evaluator_and_beats_a_grid(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = inputs(rng, 2, ytd_result=float(rng.choice([0.0, 7000.0])))
    sol = solve_p4(x, P4Params())
    check(sol, x)
    held = np.array([sum(u for u, _ in lots) for lots in x.lots])
    budget = x.cash + x.a
    for f0, f1 in itertools.product(np.linspace(0, 1, 9), repeat=2):
        sell = held * np.array([f0, f1])
        for theta in np.linspace(0, 1, 21):
            for reg in (None, 0, 1):
                proceeds = (sell * x.prices * (1 - x.costs.half_spread)).sum() - (sell > 0).sum()
                plan = np.array([theta, 1 - theta]) * budget
                buys = np.zeros(2)
                if reg is not None:
                    buys[reg] = proceeds - x.costs.fee
                    if buys[reg] < 0:  # no proceeds to fund a regular buy
                        continue
                v = evaluate(x, sell, plan, buys)
                assert v is None or v <= sol.bound + 1e-9


def test_homogeneity_in_money_units() -> None:
    """Scaling every EUR quantity (prices, lot costs, fees, cash, a, P_min, the EUR 1 minimum and
    cash-band floor, the YTD result, the bracket thresholds) by 3 leaves the optimal weights
    unchanged: the objective is dimensionless."""
    x = inputs(np.random.default_rng(7), 4, ytd_result=5000.0)
    lam = 3.0
    big = replace(
        x,
        prices=x.prices * lam,
        lots=[[(u, c * lam) for u, c in lots] for lots in x.lots],
        cash=x.cash * lam,
        a=x.a * lam,
        ytd_result=x.ytd_result * lam,
        scale=[(lo * lam, None if hi is None else hi * lam, r) for lo, hi, r in SCALE],
        costs=Costs(x.costs.fee * lam, x.costs.plan_fee * lam, x.costs.half_spread),
    )
    s1 = solve_p4(x, P4Params(p_min=10.0, gap=1e-9))  # near-zero gap: compare unique optima
    s2 = solve_p4(big, P4Params(p_min=30.0, gap=1e-9, min_order=3.0, cash_floor=3.0))
    assert s2.objective == pytest.approx(s1.objective, abs=1e-8)  # the dimensionless optimum
    # near the optimum f changes by ~ gamma * sbar * |dw|^2 ~ 1e-10, so solver tolerances fix the
    # weights only to ~ sqrt(tolerance): compare them loosely
    assert s1.weights == pytest.approx(s2.weights, abs=1e-3)


def test_recent_purchase_makes_losses_nondeductible_now() -> None:
    """Asset 0: 10 units at cost 20, price 10 (loss ~ -100); asset 1: 10 at cost 5 (gain ~ +50);
    asset 2: no lots, receives the cash. Selling 0 and 1: net result < 0, no tax. If asset 0
    was bought in the last two months, its loss is not deductible now (§6, 7): tax on the gain."""
    x = inputs(np.random.default_rng(8), 3, lots=[[(10.0, 20.0)], [(10.0, 5.0)], []],
               prices=np.array([10.0, 10.0, 10.0]))  # fmt: skip
    s = x.costs.half_spread
    sell = np.array([10.0, 10.0, 0.0])
    proceeds = 200 * (1 - s) - 2 * x.costs.fee
    plan, buys = np.array([0.0, 0.0, 102.0]), np.array([0.0, 0.0, proceeds - x.costs.fee])
    free = evaluate(x, sell, plan, buys)
    blocked_x = replace(x, recent_buy=np.array([True, False, False]))
    blocked = evaluate(blocked_x, sell, plan, buys)
    assert free is not None and blocked is not None
    gain = 10 * (10 * (1 - s) - 5) - x.costs.fee  # asset 1's result; asset 0 contributes -F only
    w_total = 302.0
    assert free - blocked == pytest.approx(savings_tax(gain - x.costs.fee, SCALE) / w_total)
    check(solve_p4(blocked_x, P4Params()), blocked_x)  # the solver's tax agrees with the ledger


def test_switches_cardinality_and_p2_feasibility() -> None:
    rng = np.random.default_rng(9)
    x = inputs(rng, 5, recent_loss_sale=np.array([True, False, False, False, False]))
    sol = solve_p4(x, P4Params(no_rebuy=True))
    assert sol.plan[0] == 0 and sol.buys[0] == 0
    sol = solve_p4(x, P4Params(K=2))
    check(sol, x)
    assert (sol.weights > 1e-9).sum() <= 2
    # Lemma 3: P2's plan allocation is feasible for P4, so P4's optimum is at least as good
    vals = np.array([sum(u for u, _ in lots) for lots in x.lots]) * x.prices
    budget = x.cash + x.a
    d = np.full(5, 0.2) * (vals.sum() + budget) - vals
    b = plan_allocation(x.sigma, d, budget, x.costs.plan_fee)
    p2 = evaluate(x, np.zeros(5), b, np.zeros(5))
    assert p2 is not None and check(solve_p4(x, P4Params()), x) >= p2 - 1e-9
