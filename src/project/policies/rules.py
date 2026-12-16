"""Policies P0, P1, P2, P3 as simulator decision rules (docs/math/policies.md §2-§5).

A policy is called as decide(k, account, path) at the decision timestamp of path month k (the
close of the last trading day of month k-1). It sees only: the account, prices up to that close,
the contribution, and the month's signals (w*_k, Sigma_k) supplied at construction, which use
data up to the source month's origin. Orders are sized at decision-time prices; for k = 0 there
is no earlier close and the close of the first trading day is used for sizing only (w* does not
depend on prices, so this leaks nothing into the choice of weights).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project.policies.qp import simplex_qp
from project.simulator.engine import MIN_ORDER, Account, Costs, Decision
from project.simulator.market import MarketPath


@dataclass(frozen=True)
class Signals:
    """Per path month k: target weights w_star[k] and covariance sigma[k], in `assets` order."""

    assets: list[str]
    w_star: np.ndarray  # (H, N)
    sigma: np.ndarray  # (H, N, N), monthly units


def decision_day(path: MarketPath, k: int) -> int:
    return int(path.last_day[k - 1]) if k > 0 else int(path.first_day[0])


def _values(acct: Account, path: MarketPath, day: int, assets: list[str]) -> np.ndarray:
    return np.array([acct.lots.holdings(a) * path.price(day, a) for a in assets])


@dataclass(frozen=True)
class P0:
    """Market ETF: C0 by one regular order in month 0, then the plan instalment a (§2)."""

    c0: float
    a: float
    asset: str = "_MKT"

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        return Decision(plan={self.asset: self.a}, buys={self.asset: self.c0} if k == 0 else {})


@dataclass(frozen=True)
class P1:
    """Naive: every month regular orders to w* exactly; contributions too; no plans (§3)."""

    sig: Signals
    c0: float
    a: float
    costs: Costs

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        day = decision_day(path, k)
        v = _values(acct, path, day, self.sig.assets)
        w_tot = v.sum() + acct.cash + self.a + (self.c0 if k == 0 else 0.0)
        w = self.sig.w_star[k]
        s, f = self.costs.half_spread, self.costs.fee

        def net_wealth(n: int) -> float:
            """Fixed point of W' = W - F n - s sum_i |w_i W' - V_i| (contraction: rate s < 1)."""
            wp = w_tot - f * n
            for _ in range(60):
                wp = w_tot - f * n - s * float(np.abs(w * wp - v).sum())
            return wp

        n, seen = 0, set()
        while True:  # n in {0..N}; each pass stops or adds a new n to `seen`: it terminates
            n_new = int((np.abs(w * net_wealth(n) - v) >= MIN_ORDER).sum())
            if n_new == n or n_new in seen:  # stable, or a cycle: the larger count is safer
                n = max(n, n_new)
                break
            seen.add(n)
            n = n_new
        delta = w * net_wealth(n) - v
        prices = np.array([path.price(day, x) for x in self.sig.assets])
        sells = {x: -d / p for x, d, p in zip(self.sig.assets, delta, prices, strict=True)
                 if d <= -MIN_ORDER}  # fmt: skip
        buys = {
            x: d * (1 + s) for x, d in zip(self.sig.assets, delta, strict=True) if d >= MIN_ORDER
        }
        return Decision(sells=sells, buys=buys)


def plan_allocation(sigma: np.ndarray, d: np.ndarray, budget: float, plan_fee: float) -> np.ndarray:
    """P2's QP (§4): min 1/2 (b-d)' Sigma (b-d), b >= 0, 1'b = budget - F_plan * #instalments.

    Instalments below EUR 1 are removed and the budget re-spread on the remaining support (the
    support only shrinks, so the loop ends); the plan fee count is solved on the final support.
    """
    support = np.arange(d.size)
    b = np.zeros(d.size)
    while support.size:
        total = budget - plan_fee * support.size
        if total < MIN_ORDER:
            return np.zeros(d.size)
        sub = sigma[np.ix_(support, support)]
        x = simplex_qp(sub, sub @ d[support], total).x
        keep = x >= MIN_ORDER
        if keep.all():
            b = np.zeros(d.size)
            b[support] = x
            return b
        support = support[keep]
    return b


@dataclass(frozen=True)
class P2:
    """Contributions only through the plan (§4); C0 by regular orders to w* in month 0."""

    sig: Signals
    c0: float
    a: float
    costs: Costs

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        day = decision_day(path, k)
        v = _values(acct, path, day, self.sig.assets)
        w = self.sig.w_star[k]
        buys: dict[str, float] = {}
        if k == 0:  # C0 -> w* by regular orders, net of one fee per order
            n = int((w * self.c0 >= MIN_ORDER).sum())
            alloc = w * max(self.c0 - self.costs.fee * n, 0.0)
            buys = {x: e for x, e in zip(self.sig.assets, alloc, strict=True) if e >= MIN_ORDER}
            v = alloc / (1 + self.costs.half_spread)  # mid value after the month-0 buys
        plan = contribution_plan(self.sig, k, v, acct.cash + self.a, self.costs)
        return Decision(plan=plan, buys=buys)


def contribution_plan(
    sig: Signals, k: int, v: np.ndarray, budget: float, costs: Costs
) -> dict[str, float]:
    """P2's rule (§4) on mid values v: d = w*(1'v + budget) - v, allocated by `plan_allocation`.

    budget = cash known at decision time + a (the plan budget; sale proceeds never fund plans).
    """
    d = sig.w_star[k] * (v.sum() + budget) - v
    b = plan_allocation(sig.sigma[k], d, budget, costs.plan_fee)
    return {x: e for x, e in zip(sig.assets, b, strict=True) if e > 0}


@dataclass(frozen=True)
class P3:
    """No-trade band (§5): regular orders back to w*_i for assets with |w_i - w*_i| > delta.

    Band buys are funded only by the band sells' estimated proceeds net of fees, scaled pro rata
    if short; contributions follow P2 on the post-band holdings. delta = inf is exactly P2.
    """

    sig: Signals
    c0: float
    a: float
    costs: Costs
    delta: float

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        if k == 0:  # month 0 as P2 (C0 to w* by regular orders)
            return P2(self.sig, self.c0, self.a, self.costs)(k, acct, path)
        day = decision_day(path, k)
        v = _values(acct, path, day, self.sig.assets)
        prices = np.array([path.price(day, x) for x in self.sig.assets])
        w, s, f = self.sig.w_star[k], self.costs.half_spread, self.costs.fee
        total = v.sum() + acct.cash + self.a  # W of §0: holdings + cash + contribution
        gap = v / total - w
        sell_mid = np.where((gap > self.delta) & (gap * total >= MIN_ORDER), gap * total, 0.0)
        need_mid = np.where((-gap > self.delta) & (-gap * total >= MIN_ORDER), -gap * total, 0.0)
        n_s, n_b = int((sell_mid > 0).sum()), int((need_mid > 0).sum())
        proceeds = float(sell_mid.sum()) * (1 - s) - f * n_s  # at decision prices
        need = float(need_mid.sum()) * (1 + s)
        scale = min(1.0, max(proceeds - f * n_b, 0.0) / need) if need > 0 else 0.0
        buy_eur = need_mid * (1 + s) * scale
        buy_eur[buy_eur < MIN_ORDER] = 0.0
        sells = {
            x: m / p for x, m, p in zip(self.sig.assets, sell_mid, prices, strict=True) if m > 0
        }
        buys = {x: e for x, e in zip(self.sig.assets, buy_eur, strict=True) if e > 0}
        v_post = v - sell_mid + buy_eur / (1 + s)
        plan = contribution_plan(self.sig, k, v_post, acct.cash + self.a, self.costs)
        return Decision(plan=plan, sells=sells, buys=buys)
