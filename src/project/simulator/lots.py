"""FIFO lot ledger (tax_scope.md §2; LIRPF art. 37.2 and art. 35).

Each buy creates a lot with unit acquisition value c = (price x units + fee) / units (art. 35.1:
fees are added). Each sell consumes lots first-in-first-out (art. 37.2) at net unit proceeds
v = (price x units - fee) / units (art. 35.2: fees are deducted), and returns the consumed slices.
A slice's realized result is units x (v - c); the two-month rule is applied later by the tax
engine, which needs the slices and the full trade log, not just these results.
Units are fractional. Within a sale of Q units, quantities within max(UNIT_TOL, REL_TOL x Q) of
zero are treated as zero: summing n lots and subtracting them one by one differ by up to about
n x eps x Q, which exceeds any absolute tolerance once Q is large (a fallen price).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

UNIT_TOL = 1e-9
REL_TOL = 1e-12  # about 4500 eps: covers n x eps for any realistic lot count n


@dataclass
class Lot:
    buy_id: int
    date: pd.Timestamp
    units: float
    unit_cost: float  # EUR per unit, fee included


@dataclass(frozen=True)
class Slice:
    buy_id: int
    buy_date: pd.Timestamp
    units: float
    unit_cost: float
    unit_proceeds: float

    @property
    def result(self) -> float:
        """Realized gain (+) or loss (-) in EUR before the two-month rule."""
        return self.units * (self.unit_proceeds - self.unit_cost)


@dataclass
class LotLedger:
    lots: dict[str, list[Lot]] = field(default_factory=dict)
    _next_id: int = 0

    def holdings(self, asset: str) -> float:
        return sum(lot.units for lot in self.lots.get(asset, []))

    def buy(self, asset: str, date: pd.Timestamp, units: float, total_cost: float) -> int:
        """Record a purchase; ``total_cost`` = price x units + fee (EUR). Returns the buy id."""
        if units <= UNIT_TOL or total_cost <= 0:
            raise ValueError("a buy needs positive units and cost")
        buy_id = self._next_id
        self._next_id += 1
        self.lots.setdefault(asset, []).append(Lot(buy_id, date, units, total_cost / units))
        return buy_id

    def sell(self, asset: str, units: float, net_proceeds: float) -> list[Slice]:
        """Consume ``units`` FIFO; ``net_proceeds`` = price x units - fee (EUR)."""
        held = self.holdings(asset)
        if units <= UNIT_TOL or units > held + UNIT_TOL:
            raise ValueError(f"cannot sell {units} units of {asset}; holding {held}")
        v = net_proceeds / units
        queue = self.lots[asset]
        slices: list[Slice] = []
        remaining = units
        tol = max(UNIT_TOL, REL_TOL * units)  # zero test for this sale: rounding scales with units
        while remaining > tol:
            if not queue:
                raise AssertionError(f"FIFO queue of {asset} exhausted, {remaining} units left")
            lot = queue[0]
            take = min(lot.units, remaining)
            slices.append(Slice(lot.buy_id, lot.date, take, lot.unit_cost, v))
            lot.units -= take
            remaining -= take
            if lot.units <= tol:
                queue.pop(0)
        return slices
