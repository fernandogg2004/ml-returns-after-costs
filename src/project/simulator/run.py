"""Path driver: monthly execution, 30-June tax, forced sales, terminal liquidation.

simulator.md §3-6.

Tax for year y is settled at the close of the last trading day of June y+1 (the approved
30-June convention). It is exact at that point: year y's recognized result depends only on
trades dated up to end-February y+1 (two-month windows of Nov-Dec y close by then), and released
deferrals count in the year of the releasing sale (tax_scope §4). If cash is short, units of the
largest position (by market value) are sold first, as a regular order (fee + spread) of gross
max(shortfall + F, EUR 1); that sale is itself taxable in its own year.
At the end of the path everything is sold at the last close, and every unpaid year (including
the final one) is liquidated and paid immediately (approved convention).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from project.simulator.engine import MIN_ORDER, Account, Costs, Decision, execute_month
from project.simulator.market import MarketPath
from project.simulator.tax import Brackets, Carry, liquidate
from project.simulator.two_month import fifo_results, replay

Decide = Callable[[int, Account, MarketPath], Decision]
Record = Callable[[int, Account, MarketPath], None]  # observer only (diagnostics.md §4.3)


@dataclass
class PathResult:
    wealth_pre: float  # mark-to-mid value before terminal liquidation
    wealth_after_tax: float  # cash after liquidation and all taxes
    contributed: float  # C0 + sum of contributions
    taxes: dict[int, float] = field(default_factory=dict)  # tax per year
    forced_sales: int = 0
    violation: bool = False  # W_T <= 0 where utility would be evaluated
    monthly_wealth: list[float] = field(default_factory=list)  # mark-to-mid at month ends
    account: Account | None = None  # final account (trade log, totals) for audits


def _value(acct: Account, path: MarketPath, day: int) -> float:
    held = {a: acct.lots.holdings(a) for a in acct.lots.lots}
    return acct.cash + sum(u * path.price(day, a) for a, u in held.items() if u > 0)


def _year_results(
    acct: Account, readings: tuple[str, str, str], two_month: bool = True
) -> dict[int, float]:
    out: dict[int, float] = {}
    for trades in acct.log.values():
        res = replay(trades, *readings) if two_month else fifo_results(trades)
        for y, v in res.items():
            if y >= 0:
                out[y] = out.get(y, 0.0) + v
    return out


def _pay(
    acct: Account, path: MarketPath, day: int, amount: float, c: Costs, res: PathResult
) -> None:
    while acct.cash + 1e-9 < amount:
        held = {a: acct.lots.holdings(a) * path.price(day, a) for a in acct.lots.lots}
        asset = max(held, key=lambda a: held[a])
        # gross proceeds: shortfall + fee, but at least the EUR 1 minimum order, else the sale
        # is dropped (possible when F < EUR 1, e.g. the fee-0 scenario); any excess stays cash
        need = max(amount - acct.cash + c.fee, MIN_ORDER)
        units = need / (path.price(day, asset) * (1 - c.half_spread))
        before = acct.cash
        acct.sell(path, day, asset, units * 1.000001, c)
        res.forced_sales += 1
        if acct.cash <= before:  # nothing left to sell: report, do not go negative
            res.violation = True
            amount = acct.cash
    acct.cash -= amount


def run_path(path: MarketPath, decide: Decide, c0: float, contribution: float, costs: Costs,
             scale: Brackets, tax_on: bool = True,
             readings: tuple[str, str, str] = ("a", "a", "a"),
             two_month: bool = True, record: Record | None = None) -> PathResult:  # fmt: skip
    """readings: the O1/O2/O3 two-month readings; two_month=False recognizes raw FIFO results
    (secondary_runs.md §7a). The defaults are the primary configuration.
    record(k, acct, path), if given, sees the account after month k's executions and before
    that month's tax payment (diagnostics.md §4.3); it must not modify the account."""
    acct = Account()
    res = PathResult(0.0, 0.0, c0 + contribution * path.n_months)
    carries: list[Carry] = []
    paid_through = path.dates[0].year - 1
    for k in range(path.n_months):
        execute_month(
            acct, path, k, decide(k, acct, path), (c0 if k == 0 else 0.0) + contribution, costs
        )
        if record is not None:
            record(k, acct, path)
        last = int(path.last_day[k])
        if tax_on and path.dates[last].month == 6 and path.dates[last].year - 1 > paid_through:
            y = path.dates[last].year - 1
            result = _year_results(acct, readings, two_month).get(y, 0.0)
            yr = liquidate(y, 0.0, result, carries, scale)
            carries, res.taxes[y], paid_through = yr.carryforwards, yr.tax, y
            _pay(acct, path, last, yr.tax, costs, res)
        res.monthly_wealth.append(_value(acct, path, last))
    end = int(path.last_day[-1])
    res.wealth_pre = _value(acct, path, end)
    for a in list(acct.lots.lots):  # terminal liquidation
        if acct.lots.holdings(a) > 0:
            acct.sell(path, end, a, acct.lots.holdings(a), costs)
    if tax_on:
        results = _year_results(acct, readings, two_month)
        for y in range(paid_through + 1, path.dates[end].year + 1):
            yr = liquidate(y, 0.0, results.get(y, 0.0), carries, scale)
            carries, res.taxes[y] = yr.carryforwards, yr.tax
            _pay(acct, path, end, yr.tax, costs, res)
    res.wealth_after_tax = acct.cash
    res.account = acct
    res.violation = res.violation or res.wealth_after_tax <= 0
    return res
