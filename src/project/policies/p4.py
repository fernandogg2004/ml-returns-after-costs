"""P4 as a simulator decision rule: provisional tax state + the MIQP (docs/math/policies.md §6).

At the decision for path month k the policy reads, from trades dated before the decision only:
  - FIFO lots (units, unit cost incl. fee) per asset
  - recent_buy[i]: a purchase of i in [S - 2 months, S), S = the month's first trading day
  - recent_loss_sale[i]: a sale of i at a loss (ledger replay) in [S - 2 months, S)
  - the provisional year-to-date result of S's tax year (two_month.replay on the log so far)
  - the carryforward available that year (liquidating earlier years on the provisional results)
Windows are anchored at S (regular-order execution); plans execute a few days later, so the
window is an *approximation* of the exact one, which the offline tax engine applies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from project.policies.miqp import P4Inputs, P4Params, P4Solution, solve_p4
from project.policies.rules import P2, Signals, decision_day
from project.simulator.engine import Account, Costs, Decision
from project.simulator.lots import LotLedger
from project.simulator.market import MarketPath
from project.simulator.tax import CARRY_YEARS, Brackets, Carry, liquidate
from project.simulator.two_month import MONTHS, Trade, replay


def bucket_lots(lots: list[tuple[float, float]], l_max: int) -> list[tuple[float, float]]:
    """Approximation A-1 (policies.md §8a): merge consecutive FIFO lots into <= l_max buckets of
    nearly equal units; each keeps total units and total cost (units-weighted average unit cost).

    Lot j goes to bucket floor(l_max * (units before j + u_j / 2) / total): contiguous, in order.
    """
    total = sum(u for u, _ in lots)
    if len(lots) <= l_max or total <= 0:
        return list(lots)
    out: dict[int, list[float]] = {}
    before = 0.0
    for u, c in lots:
        b = min(int(l_max * (before + u / 2) / total), l_max - 1)
        acc = out.setdefault(b, [0.0, 0.0])
        acc[0] += u
        acc[1] += u * c
        before += u
    return [(acc[0], acc[1] / acc[0]) for _, acc in sorted(out.items())]


def year_results(acct: Account, readings: tuple[str, str, str]) -> dict[int, float]:
    out: dict[int, float] = {}
    for trades in acct.log.values():
        for y, v in replay(trades, *readings).items():
            if y >= 0:
                out[y] = out.get(y, 0.0) + v
    return out


def carry_available(results: dict[int, float], year: int, scale: Brackets) -> float:
    """Loss carryforward (EUR, >= 0) usable in `year`, liquidating earlier years in order."""
    carries: list[Carry] = []
    for y in range(min(results, default=year), year):
        carries = liquidate(y, 0.0, results.get(y, 0.0), carries, scale).carryforwards
    # a loss of year y is usable in y+1 .. y+CARRY_YEARS; older ones expire at the next liquidation
    return -sum(c.amount for c in carries if c.component == "b" and c.year >= year - CARRY_YEARS)


def loss_sale_since(trades: list[Trade], since: pd.Timestamp) -> bool:
    """True if a sale dated >= since realized a net loss (FIFO, before the two-month rule)."""
    led = LotLedger()
    for t in sorted(trades, key=lambda t: t.seq):
        if t.side == "buy":
            led.buy("x", t.date, t.units, t.gross + t.fee)
        else:
            res = sum(sl.result for sl in led.sell("x", t.units, t.gross - t.fee))
            if t.date >= since and res < 0:
                return True
    return False


@dataclass(frozen=True)
class P4:
    sig: Signals  # sigma per path month (w_star unused)
    mu: np.ndarray  # (H, N) forecasts per path month
    gamma: float
    c0: float
    a: float
    costs: Costs
    scale: Brackets
    params: P4Params = field(default_factory=P4Params)
    readings: tuple[str, str, str] = ("a", "a", "a")
    l_max: int | None = 4  # lot buckets for the decision (A-1, §8a); None = exact lots
    solves: list[P4Solution] = field(default_factory=list)  # audit trail (status, gap, time)
    fallbacks: list[int] = field(default_factory=list)  # months that used the P2 rule (§8a)

    def __call__(self, k: int, acct: Account, path: MarketPath) -> Decision:
        day = decision_day(path, k)
        assets = self.sig.assets
        start = path.dates[int(path.first_day[k])]
        since = start - MONTHS
        logs = [acct.log.get(x, []) for x in assets]
        results = year_results(acct, self.readings)
        x = P4Inputs(
            mu=self.mu[k],
            sigma=self.sig.sigma[k],
            gamma=self.gamma,
            prices=np.array([path.price(day, x) for x in assets]),
            lots=[self._lots(acct, x) for x in assets],
            cash=acct.cash + (self.c0 if k == 0 else 0.0),
            a=self.a,
            recent_buy=np.array(
                [any(t.side == "buy" and t.date >= since for t in lg) for lg in logs]
            ),
            recent_loss_sale=np.array([loss_sale_since(lg, since) for lg in logs]),
            ytd_result=results.get(start.year, 0.0),
            carryforward=carry_available(results, start.year, self.scale),
            scale=self.scale,
            costs=self.costs,
            plan_budget=self.a if k == 0 else None,  # C0 by regular orders (prereg §4)
        )
        sol = solve_p4(x, self.params)
        self.solves.append(sol)
        if not sol.found:  # no feasible point in time: P2's rule, always feasible (§8a)
            self.fallbacks.append(k)
            return P2(self.sig, self.c0, self.a, self.costs)(k, acct, path)

        def nz(v: np.ndarray) -> dict[str, float]:
            return {a: float(e) for a, e in zip(assets, v, strict=True) if e > 0}

        return Decision(plan=nz(sol.plan), buys=nz(sol.buys), sells=nz(sol.sell_units))

    def _lots(self, acct: Account, asset: str) -> list[tuple[float, float]]:
        lots = [(lot.units, lot.unit_cost) for lot in acct.lots.lots.get(asset, [])]
        return lots if self.l_max is None else bucket_lots(lots, self.l_max)
