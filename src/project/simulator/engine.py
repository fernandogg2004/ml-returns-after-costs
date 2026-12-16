"""Order execution within a path month (simulator.md §3 steps 2-5, §4).

Step 2  contribution credited to cash (month 0 also receives C0, passed in by the caller);
Step 3  close of the first trading day: regular sells (units), then regular buys (EUR to spend
        on the asset, fee excluded), each with fee F and half-spread s in the price; proceeds are
        usable the same day; a buy is trimmed to available cash; orders below MIN_ORDER EUR are
        dropped and counted;
Step 4  close of the plan day: the month's plan (EUR per asset) executes only if cash covers all
        instalments plus F_plan each (all-or-nothing, approved); units are floored to 4 decimals.
Every execution appends to the trade log: buys record gross = units x P (1 + s) and the fee
(acquisition value, art. 35.1), sells record gross = units x P (1 - s) and the fee (art. 35.2).
Invariant: cash >= 0 after every execution (checked).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from project.simulator.lots import UNIT_TOL, LotLedger
from project.simulator.market import MarketPath
from project.simulator.two_month import Trade

MIN_ORDER = 1.0  # EUR, TR fractional minimum (frictions.yaml)


@dataclass(frozen=True)
class Costs:
    fee: float = 1.0  # F, EUR per regular order
    plan_fee: float = 0.0  # F_plan, EUR per plan instalment (primary scenario)
    half_spread: float = 0.0  # s, fraction of price


@dataclass(frozen=True)
class Decision:
    plan: dict[str, float] = field(default_factory=dict)  # EUR per asset, executed on plan day
    sells: dict[str, float] = field(default_factory=dict)  # units per asset
    buys: dict[str, float] = field(default_factory=dict)  # EUR to spend per asset (ex fee)


@dataclass
class Account:
    cash: float = 0.0
    lots: LotLedger = field(default_factory=LotLedger)
    log: dict[str, list[Trade]] = field(default_factory=dict)  # per asset, for the tax engine
    seq: int = 0
    fees: float = 0.0
    spread_cost: float = 0.0
    dropped: int = 0
    plan_skips: int = 0

    def _record(self, asset: str, day: int, path: MarketPath, side: str, units: float,
                gross: float, fee: float, mid: float) -> None:  # fmt: skip
        self.log.setdefault(asset, []).append(
            Trade(self.seq, path.dates[day], side, units, gross, fee)
        )
        self.seq += 1
        self.fees += fee
        self.spread_cost += abs(gross - units * mid)
        if self.cash < -1e-9:
            raise AssertionError(f"negative cash {self.cash} after {side} {asset}")

    def sell(self, path: MarketPath, day: int, asset: str, units: float, c: Costs) -> None:
        units = min(units, self.lots.holdings(asset))
        mid = path.price(day, asset)
        gross = units * mid * (1 - c.half_spread)
        if units <= UNIT_TOL or gross < MIN_ORDER or self.cash + gross - c.fee < 0:
            self.dropped += 1  # also: proceeds plus cash cannot cover the fee (cash stays >= 0)
            return
        self.lots.sell(asset, units, gross - c.fee)
        self.cash += gross - c.fee
        self._record(asset, day, path, "sell", units, gross, c.fee, mid)

    def buy(self, path: MarketPath, day: int, asset: str, eur: float, fee: float, c: Costs,
            plan: bool = False, reserve: float = 0.0) -> None:  # fmt: skip
        spend = min(eur, self.cash - fee - reserve)  # reserve: cash kept for the plan (S-1)
        if spend < MIN_ORDER:
            self.dropped += 1
            return
        mid = path.price(day, asset)
        units = spend / (mid * (1 + c.half_spread))
        if plan:
            units = math.floor(units * 1e4) / 1e4  # plan rounding to 4 decimals (frictions)
        gross = units * mid * (1 + c.half_spread)
        self.lots.buy(asset, path.dates[day], units, gross + fee)
        self.cash -= gross + fee
        self._record(asset, day, path, "buy", units, gross, fee, mid)


def execute_month(acct: Account, path: MarketPath, k: int, decision: Decision,
                  contribution: float, c: Costs) -> None:  # fmt: skip
    acct.cash += contribution  # step 2
    items = {a: v for a, v in decision.plan.items() if v > 0}
    reserve = sum(items.values()) + c.plan_fee * len(items)  # S-1 (simulator.md §2, step 3)
    d1 = int(path.first_day[k])  # step 3: sells, then buys (never into the plan reserve)
    for asset, units in decision.sells.items():
        acct.sell(path, d1, asset, units, c)
    for asset, eur in decision.buys.items():
        acct.buy(path, d1, asset, eur, c.fee, c, reserve=reserve)
    dp = int(path.plan_day[k])  # step 4: all-or-nothing plan
    if items:
        if acct.cash + 1e-12 < sum(items.values()) + c.plan_fee * len(items):
            acct.plan_skips += 1
            return
        for asset, eur in items.items():
            acct.buy(path, dp, asset, eur, c.plan_fee, c, plan=True)
