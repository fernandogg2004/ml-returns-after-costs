"""P4: single-period MIQP with fixed costs, FIFO lots and immediate tax (docs/math/policies.md §6).

Every money quantity is divided by W = 1'V + cash + a, so variables are fractions of wealth and
the objective is dimensionless (§6 dimension check): fees, the EUR 1 minimum, P_min, lot values,
the year-to-date result and the bracket thresholds all enter as EUR / W. Buy variables p_i, r_i
are *mid values* bought; the cash they cost is (1 + s) times that, exactly as the engine charges.
Solver: SCIP via pyscipopt (gap and time limit reported). w' Sigma w enters through an epigraph
variable q >= w' Sigma w (a convex quadratic constraint); at the optimum q = w' Sigma w.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pyscipopt import Model, quicksum

from project.simulator.engine import MIN_ORDER, Costs
from project.simulator.tax import Brackets, savings_tax


def scale_pieces(scale: Brackets) -> list[tuple[float, float]]:
    """Affine pieces (rate, intercept) with S(x) = max_j (rate_j x - intercept_j) for x >= 0."""
    return [(r, r * lo - savings_tax(lo, scale)) for lo, _hi, r in scale]


@dataclass(frozen=True)
class P4Inputs:
    mu: np.ndarray  # (N,) forecast, 1/month
    sigma: np.ndarray  # (N, N) covariance, monthly
    gamma: float
    prices: np.ndarray  # (N,) decision-time mid prices
    lots: list[list[tuple[float, float]]]  # per asset, FIFO order: (units, unit cost incl. fee)
    cash: float
    a: float  # contribution arriving this month
    recent_buy: np.ndarray  # (N,) bool: bought in the two months before the decision
    recent_loss_sale: np.ndarray  # (N,) bool: sold at a loss in the previous two months
    ytd_result: float  # provisional recognized result of the current tax year (EUR)
    carryforward: float  # loss carryforward usable this year (EUR, >= 0)
    scale: Brackets
    costs: Costs
    plan_budget: float | None = None  # EUR plans may use; None = cash + a (month 0: a only)


@dataclass(frozen=True)
class P4Params:
    K: int = 49
    p_min: float = 0.0  # EUR
    no_rebuy: bool = False
    gap: float = 1e-4
    time_limit: float = 60.0  # seconds per solve
    min_order: float = MIN_ORDER  # EUR (TR fractional minimum)
    cash_floor: float = 1.0  # EUR: cash band upper limit is max(cash_floor, 0.001 W)


@dataclass(frozen=True)
class P4Solution:
    plan: np.ndarray  # EUR to spend per asset on the plan day (incl. spread)
    buys: np.ndarray  # EUR to spend per asset by regular order (incl. spread, ex fee)
    sell_units: np.ndarray
    weights: np.ndarray  # post-trade mid weights (fractions of W)
    objective: float
    bound: float  # SCIP dual bound: certifies the gap when the time limit binds
    status: str
    seconds: float
    tax_increment: float  # EUR, immediate tax of this month's sales
    found: bool = True  # False: no feasible point within the time limit (orders all zero)


def solve_p4(x: P4Inputs, prm: P4Params) -> P4Solution:
    n = x.mu.size
    vals = np.array([sum(u for u, _ in lots) for lots in x.lots]) * x.prices
    W = float(vals.sum() + x.cash + x.a)
    s, f, fp, one = x.costs.half_spread, x.costs.fee / W, x.costs.plan_fee / W, prm.min_order / W
    m = Model()
    m.hideOutput()
    m.setParam("limits/gap", prm.gap)
    m.setParam("limits/time", prm.time_limit)

    def B(name: str) -> Any:
        return m.addVar(name, vtype="B")

    p = [m.addVar(f"p{i}", lb=0, ub=1) for i in range(n)]
    r = [m.addVar(f"r{i}", lb=0, ub=1) for i in range(n)]
    dp, dr, ds, z = ([B(f"{k}{i}") for i in range(n)] for k in ("dp", "dr", "ds", "z"))
    xs: list[list[Any]] = []  # mid value sold from each lot, fraction of W
    gain = []
    for i in range(n):
        lot_val = [u * x.prices[i] / W for u, _ in x.lots[i]]
        xi = [m.addVar(f"x{i}_{k}", lb=0, ub=lv) for k, lv in enumerate(lot_val)]
        for k in range(len(xi) - 1):  # FIFO, incremental: lot k+1 only after lot k is exhausted
            y = B(f"y{i}_{k}")
            m.addCons(xi[k] >= lot_val[k] * y)
            m.addCons(xi[k + 1] <= lot_val[k + 1] * y)
        slopes = _slopes(x, i)  # provisional two-month rule inside (§6, item 7)
        sold = quicksum(xi) if xi else 0.0
        m.addCons(sold <= (vals[i] / W) * ds[i])
        m.addCons((1 - s) * sold >= one * ds[i])
        for v, d in ((p[i], dp[i]), (r[i], dr[i])):
            m.addCons(v <= d)
            m.addCons((1 + s) * v >= one * d)
        m.addCons(ds[i] + dp[i] <= 1)
        m.addCons(ds[i] + dr[i] <= 1)
        if prm.no_rebuy and x.recent_loss_sale[i]:
            m.addCons(dp[i] + dr[i] == 0)
        xs.append(xi)
        gain.append(quicksum(g * v for g, v in zip(slopes, xi, strict=True)) - f * ds[i])
    w = [vals[i] / W - (quicksum(xs[i]) if xs[i] else 0.0) + p[i] + r[i] for i in range(n)]
    for i in range(n):
        m.addCons(w[i] <= z[i])
        m.addCons(w[i] >= (prm.p_min / W) * z[i])
    m.addCons(quicksum(z) <= prm.K)
    sold_all = quicksum(v for xi in xs for v in xi)
    spend = quicksum((1 + s) * (r[i] + p[i]) + f * dr[i] + fp * dp[i] for i in range(n))
    cash_post = (x.cash + x.a) / W + (1 - s) * sold_all - f * quicksum(ds) - spend
    eps_c = max(prm.cash_floor, 0.001 * W) / W
    m.addCons(cash_post >= 0)
    m.addCons(cash_post <= eps_c)
    plan_cash = x.cash + x.a if x.plan_budget is None else x.plan_budget
    m.addCons(quicksum((1 + s) * p[i] + fp * dp[i] for i in range(n)) <= plan_cash / W)
    t = m.addVar("t", lb=0)
    base = (x.ytd_result - x.carryforward) / W + quicksum(gain)
    for rate, icpt in scale_pieces(x.scale):
        m.addCons(t >= rate * base - icpt / W)
    t0 = savings_tax(x.ytd_result - x.carryforward, x.scale) / W
    # q >= w' (Sigma / sbar) w: scaled so the constraint is O(1) and SCIP's absolute feasibility
    # tolerance (1e-6) is small relative to it; the objective uses gamma * sbar / 2 * q.
    sbar = float(np.trace(x.sigma)) / n
    q = m.addVar("q", lb=0)
    sig = x.sigma / sbar
    m.addCons(quicksum(float(sig[i, j]) * w[i] * w[j] for i in range(n) for j in range(n)) <= q)
    costs = (f * (quicksum(ds) + quicksum(dr)) + fp * quicksum(dp)
             + s * (sold_all + quicksum(p) + quicksum(r)))  # fmt: skip
    m.setObjective(quicksum(float(x.mu[i]) * w[i] for i in range(n)) - x.gamma * sbar / 2 * q
                   - costs - (t - t0), "maximize")  # fmt: skip
    m.optimize()
    if m.getNSols() == 0:  # e.g. time limit before any feasible point: report, never guess
        zero = np.zeros(n)
        return P4Solution(plan=zero, buys=zero, sell_units=zero, weights=vals / W,
                          objective=float("nan"), bound=float(m.getDualbound()),
                          status=str(m.getStatus()), seconds=float(m.getSolvingTime()),
                          tax_increment=0.0, found=False)  # fmt: skip
    val = m.getVal
    # SCIP satisfies constraints to an absolute 1e-6 (fractions of W): clip the reported orders so
    # they are physically valid (no sale above holdings, no negative amount)
    sold_i = np.clip([sum(val(v) for v in xi) for xi in xs], 0.0, vals / W)
    pv = np.maximum([val(v) for v in p], 0.0)
    rv = np.maximum([val(v) for v in r], 0.0)
    over = ((1 + s) * pv.sum() + fp * float(np.sum(pv > 0))) / (plan_cash / W)
    if over > 1:  # tolerance overshoot would trigger the engine's all-or-nothing plan skip
        pv = pv / (over * (1 + 1e-9))  # tiny margin against floating-point rounding

    def on(v: list[Any]) -> np.ndarray:
        return np.array([val(d) > 0.5 for d in v])

    wv = vals / W - sold_i + pv + rv
    # exact objective of the returned point (constraints hold to SCIP's tolerances)
    g = [sum(val(xv) * gk for xv, gk in zip(xs[i], _slopes(x, i), strict=True)) for i in range(n)]
    base_v = x.ytd_result - x.carryforward + W * (sum(g) - f * on(ds).sum())
    dtax = savings_tax(base_v, x.scale) - t0 * W
    cost_v = (f * (on(ds).sum() + on(dr).sum()) + fp * on(dp).sum()
              + s * (sold_i.sum() + pv.sum() + rv.sum()))  # fmt: skip
    exact = float(x.mu @ wv - x.gamma / 2 * wv @ x.sigma @ wv - cost_v - dtax / W)
    return P4Solution(
        plan=pv * (1 + s) * W,
        buys=rv * (1 + s) * W,
        sell_units=sold_i * W / x.prices,
        weights=wv,
        objective=exact,
        bound=float(m.getDualbound()),
        status=str(m.getStatus()),
        seconds=float(m.getSolvingTime()),
        tax_increment=dtax,
    )


def _slopes(x: P4Inputs, i: int) -> list[float]:
    """Realized result per unit of mid value sold from each lot of asset i (§6, item 7)."""
    g = [(1 - x.costs.half_spread) - c / x.prices[i] for _, c in x.lots[i]]
    return [max(v, 0.0) for v in g] if x.recent_buy[i] else g
