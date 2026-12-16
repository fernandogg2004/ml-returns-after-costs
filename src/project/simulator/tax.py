"""Spanish savings-base tax: scale and annual liquidation (tax_scope.md §4; frictions.yaml `tax`).

Savings scale S(B): combined state + regional brackets from config (19/21/23/27/30%, 2025 law,
applied to every simulated year: D-003). S is continuous, piecewise linear, non-decreasing,
convex, S(0) = 0, and 0.19 B <= S(B) <= 0.30 B (tax_scope Proposition 1).

Annual liquidation (LIRPF art. 49; ordering per tax_scope §4, an approved assumption):
  components  a = capital-mobiliario income (0 under R3: accumulating ETFs, interest ignored)
              b = net gains and losses after the two-month rule
  1. each component is already netted within itself (inputs a, b);
  2. a negative component offsets the other's positive balance up to 25% of that balance;
  3. carryforwards from the previous 4 years, oldest first, are used at the maximum possible:
     first against their own component, then against the other component within the same
     25% cap (one cap per receiving component per year, shared with step 2);
  4. remaining negative balances become new carryforwards; ones older than 4 years expire.
  Savings base B = max(a, 0) + max(b, 0); tax = S(B).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

Brackets = list[tuple[float, float | None, float]]  # (lower, upper or None, marginal rate)
CROSS_CAP = 0.25
CARRY_YEARS = 4


def load_scale(path: Path = Path("config/frictions.yaml")) -> Brackets:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [(float(lo), None if hi is None else float(hi), float(r))
            for lo, hi, r in cfg["tax"]["savings_base_scale"]["brackets"]]  # fmt: skip


def savings_tax(base: float, scale: Brackets) -> float:
    if base <= 0:
        return 0.0
    tax = 0.0
    for lo, hi, rate in scale:
        if base > lo:
            tax += (min(base, hi) - lo if hi is not None else base - lo) * rate
    return tax


@dataclass(frozen=True)
class Carry:
    year: int  # year the loss arose
    component: str  # "a" or "b"
    amount: float  # remaining loss, negative


@dataclass(frozen=True)
class YearResult:
    base: float
    tax: float
    carryforwards: list[Carry]
    used: float  # total carryforward used this year (positive EUR)
    expired: float  # total carryforward that expired unused (positive EUR)


def liquidate(year: int, a: float, b: float, carries: list[Carry], scale: Brackets) -> YearResult:
    bal = {"a": a, "b": b}
    cap = {"a": CROSS_CAP * max(a, 0.0), "b": CROSS_CAP * max(b, 0.0)}  # cross-offset room
    other = {"a": "b", "b": "a"}
    for neg in ("a", "b"):  # step 2: current-year cross offset
        pos = other[neg]
        if bal[neg] < 0 and bal[pos] > 0:
            x = min(-bal[neg], cap[pos], bal[pos])
            bal[neg] += x
            bal[pos] -= x
            cap[pos] -= x
    live = sorted((c for c in carries if year - c.year <= CARRY_YEARS), key=lambda c: c.year)
    expired = -sum(c.amount for c in carries if year - c.year > CARRY_YEARS)
    new: list[Carry] = []
    used = 0.0
    for c in live:  # step 3: oldest first, own component, then other within the cap
        left = -c.amount
        own = min(left, max(bal[c.component], 0.0))
        bal[c.component] -= own
        left -= own
        pos = other[c.component]
        cross = min(left, cap[pos], max(bal[pos], 0.0))
        bal[pos] -= cross
        cap[pos] -= cross
        left -= cross
        used += own + cross
        if left > 1e-12:
            new.append(Carry(c.year, c.component, -left))
    for comp in ("a", "b"):  # step 4: this year's remaining losses
        if bal[comp] < 0:
            new.append(Carry(year, comp, bal[comp]))
            bal[comp] = 0.0
    base = max(bal["a"], 0.0) + max(bal["b"], 0.0)
    return YearResult(base, savings_tax(base, scale), new, used, expired)
