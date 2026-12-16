"""P5: one-step lookahead on a parametric approximate value function (docs/math/adp.md Part B).

Each month P5 scores 73 candidate trades d (no band trade, or sell width x buy width x tax filter):

    J(d) = W [ a_h mu'w_d - h gamma/2 w_d' Sigma w_d ] - C(d) - lam dT(d)      (EUR, adp.md §5.2)

and executes the argmax (ties: fewest orders), then P2's contribution rule.
  w_d   post-trade weights; proceeds left unspent count as invested at w*, where next month's
        plan sends them (D-015). W pre-trade wealth incl. the contribution (EUR)
  a_h   sum_{j<h} b_j, b_j the persistence of the forecast (frozen on K, design_numbers.yaml)
  h     benefit horizon in months, min(h, months left); h = 0 is defined as P2
  C     fees and half-spreads of the orders, plus g x unspent proceeds (one month out of the
        market, D-015) (EUR)
  dT    incremental provisional savings tax of the month's sales (EUR), P4's convention: losses of
        assets bought in the last two months do not count (conservative approximation)
  lam   (1 - tau)(1 - (1 + g)^-(months left)): cost today of one euro of tax paid now instead of
        at the end (Proposition 6; flat tau, growth g: modeling assumptions)
Sizing and funding are P3's: trades go back to w*, buys are paid only by the month's sales.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from project.policies.p4 import carry_available
from project.policies.rules import P2, Signals, contribution_plan, decision_day
from project.simulator.engine import MIN_ORDER, Account, Costs, Decision
from project.simulator.market import MarketPath
from project.simulator.tax import Brackets, savings_tax
from project.simulator.two_month import MONTHS, replay

WIDTHS = (0.25, 0.10, 0.05, 0.02, 0.01, 0.005)  # the Phase 6 grid of P3
NONE = (np.inf, np.inf, False)
# (sell width, buy width, sell only positions without a gain); widest first, "none" at index 0
CANDIDATES = [NONE] + [(s, b, f) for s in WIDTHS for b in WIDTHS for f in (False, True)]


def deferral_cost(months_left: int, tau: float, growth: float) -> float:
    """lam of Proposition 6: PV of the growth lost on one euro of tax paid now."""
    return (1 - tau) * (1 - (1 + growth) ** -months_left)


@dataclass(frozen=True)
class Trades:
    """Candidate trades at decision prices; rows = candidates, columns = assets (EUR)."""

    sell_mid: np.ndarray
    buy_eur: np.ndarray  # EUR to spend, spread included, fee excluded
    v_post: np.ndarray  # mid values after the band trades, before the contribution
    orders: np.ndarray  # number of orders
    cost: np.ndarray  # fees + half-spreads
    idle: np.ndarray  # sale proceeds not spent on buys this month (cash until the next plan)


def candidate_trades(v: np.ndarray, total: float, w: np.ndarray, no_gain: np.ndarray,
                     costs: Costs) -> Trades:  # fmt: skip
    """P3's band rule (rules.P3) for every candidate at once; equal widths, no filter = P3."""
    s, f = costs.half_spread, costs.fee
    gap = v / total - w
    ds = np.array([c[0] for c in CANDIDATES])[:, None]
    db = np.array([c[1] for c in CANDIDATES])[:, None]
    filt = np.array([c[2] for c in CANDIDATES])[:, None]
    sell = (gap > ds) & (gap * total >= MIN_ORDER) & (~filt | no_gain)
    sell_mid = np.where(sell, gap * total, 0.0)
    need = np.where((-gap > db) & (-gap * total >= MIN_ORDER), -gap * total, 0.0)
    proceeds = sell_mid.sum(axis=1) * (1 - s) - f * sell.sum(axis=1)
    room = np.maximum(proceeds - f * (need > 0).sum(axis=1), 0.0)
    want = need.sum(axis=1) * (1 + s)
    scale = np.minimum(1.0, np.divide(room, want, out=np.zeros_like(room), where=want > 0))
    buy_eur = need * (1 + s) * scale[:, None]
    buy_eur[buy_eur < MIN_ORDER] = 0.0
    buy_mid = buy_eur / (1 + s)
    orders = sell.sum(axis=1) + (buy_eur > 0).sum(axis=1)
    cost = f * orders + s * (sell_mid.sum(axis=1) + buy_mid.sum(axis=1))
    idle = np.maximum(proceeds - buy_eur.sum(axis=1) - f * (buy_eur > 0).sum(axis=1), 0.0)
    return Trades(sell_mid, buy_eur, v - sell_mid + buy_mid, orders, cost, idle)


def sale_results(acct: Account, assets: list[str], prices: np.ndarray, sell_mid: np.ndarray,
                 since: pd.Timestamp, costs: Costs) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """FIFO result (EUR, net of fee) of selling sell_mid[i] of each asset: raw, and as counted
    now (loss slices dropped if the asset was bought on or after ``since``: P4's convention)."""
    raw, counted = np.zeros(len(assets)), np.zeros(len(assets))
    for i in np.flatnonzero(sell_mid > 0):
        left = sell_mid[i] / prices[i]
        net = prices[i] * (1 - costs.half_spread)
        recent = any(t.side == "buy" and t.date >= since for t in acct.log.get(assets[i], []))
        for lot in acct.lots.lots.get(assets[i], []):
            take = min(lot.units, left)
            res = take * (net - lot.unit_cost)
            raw[i] += res
            counted[i] += max(res, 0.0) if recent else res
            left -= take
            if left <= 0:
                break
        raw[i] -= costs.fee
        counted[i] -= costs.fee
    return raw, counted


Replays = dict[str, tuple[int, dict[int, float]]]  # asset -> (trades replayed, result by year)


def year_results_sold(acct: Account, readings: tuple[str, str, str],
                      cache: Replays | None = None) -> dict[int, float]:  # fmt: skip
    """p4.year_results, skipping assets never sold (their replay recognizes nothing).

    cache: an asset's replay is a function of its trade log, and the log is append-only within a
    path, so a replay is reused exactly while the log has the same length."""
    cache = {} if cache is None else cache
    out: dict[int, float] = {}
    for asset, trades in acct.log.items():
        if asset not in cache or cache[asset][0] != len(trades):
            sold = any(t.side == "sell" for t in trades)
            cache[asset] = (len(trades), replay(trades, *readings) if sold else {})
        for y, v in cache[asset][1].items():
            if y >= 0:
                out[y] = out.get(y, 0.0) + v
    return out


@dataclass(frozen=True)
class P5:
    sig: Signals
    mu: np.ndarray  # (H, N) forecasts per path month
    gamma: float
    c0: float
    a: float
    costs: Costs
    scale: Brackets
    h: int
    b: tuple[float, ...]  # persistence b_0 = 1, b_1, ...; needs at least h terms
    growth: float = 0.005  # monthly, for lam and idle proceeds (modeling assumption)
    readings: tuple[str, str, str] = ("a", "a", "a")
    chosen: list[int] = field(default_factory=list)  # candidate index per month (audit)
    replays: Replays = field(default_factory=dict)  # one path per policy object

    def __post_init__(self) -> None:
        if not 0 <= self.h <= len(self.b):
            raise ValueError("need 0 <= h <= len(b)")

    def scores(self, k: int, acct: Account, path: MarketPath) -> tuple[np.ndarray, Trades]:
        """J(d) for every candidate and the trades behind it."""
        day, assets, w = decision_day(path, k), self.sig.assets, self.sig.w_star[k]
        prices = np.array([path.price(day, x) for x in assets])
        v = np.array([acct.lots.holdings(x) for x in assets]) * prices
        total = float(v.sum() + acct.cash + self.a)
        over = v - w * total  # every sale goes back to w*, so its result does not depend on d
        start = path.dates[int(path.first_day[k])]
        raw, counted = sale_results(acct, assets, prices, np.where(over >= MIN_ORDER, over, 0.0),
                                    start - MONTHS, self.costs)  # fmt: skip
        tr = candidate_trades(v, total, w, raw <= 0, self.costs)
        left = path.n_months - k
        h = min(self.h, left)
        held = tr.v_post + tr.idle[:, None] * w  # D-015
        size = held.sum(axis=1, keepdims=True)
        x = np.divide(held, size, out=np.tile(w, (len(held), 1)), where=size > 0)
        risk = np.einsum("di,ij,dj->d", x, self.sig.sigma[k], x)
        benefit = total * (sum(self.b[:h]) * (x @ self.mu[k]) - h * self.gamma / 2 * risk)
        res = year_results_sold(acct, self.readings, self.replays)
        base = res.get(start.year, 0.0) - carry_available(res, start.year, self.scale)
        t0 = savings_tax(base, self.scale)
        gains = (tr.sell_mid > 0) @ counted
        tax = np.array([savings_tax(base + g, self.scale) - t0 for g in gains])
        lam = deferral_cost(left, self.scale[0][2], self.growth)
        return benefit - tr.cost - self.growth * tr.idle - lam * tax, tr

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        if k == 0:
            self.replays.clear()
        if k == 0 or self.h == 0:
            return P2(self.sig, self.c0, self.a, self.costs)(k, acct, path)
        score, tr = self.scores(k, acct, path)
        best = np.flatnonzero(score == score.max())
        d = int(best[np.argmin(tr.orders[best])])  # ties: fewest orders, then widest (first)
        self.chosen.append(d)
        day, assets = decision_day(path, k), self.sig.assets
        sells = {x: float(m / path.price(day, x))
                 for x, m in zip(assets, tr.sell_mid[d], strict=True) if m > 0}  # fmt: skip
        buys = {x: float(e) for x, e in zip(assets, tr.buy_eur[d], strict=True) if e > 0}
        plan = contribution_plan(self.sig, k, tr.v_post[d], acct.cash + self.a, self.costs)
        return Decision(plan=plan, sells=sells, buys=buys)
