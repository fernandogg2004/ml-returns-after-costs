"""Wealth decomposition: accounting (diagnostics.md §5.1) and Shapley over frictions (§5.2).

Accounting, per path (a definition, not a finding):
    W_T = paid + G - Phi - S - Theta,   paid = C0 + sum_k f_k,
fees Phi, spread cost S, taxes Theta from the Account; G is the residual, the investment profit
at mid prices before costs. Independent check: after terminal liquidation every unit is sold,
so G = sum_sells n P_mid - sum_buys n P_mid, with n P_mid = gross / (1 -+ s) recovered from
each trade's gross amount (buys pay P_mid (1 + s), sells receive P_mid (1 - s)).

Shapley (Shapley 1953), for a value v(S) of each set S of frictions switched on:
    phi_i = sum_{S not containing i} |S|! (n - |S| - 1)! / n! [v(S + i) - v(S)]
Proposition 4 (efficiency): v(all) = v(empty) + sum_i phi_i, whatever the order of switching.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from math import factorial

import numpy as np

from project.simulator.engine import Costs
from project.simulator.run import PathResult


def accounting(res: PathResult, costs: Costs) -> dict[str, float]:
    """The §5.1 terms of one path, with G both as residual and recomputed from the trade log."""
    if res.account is None or res.violation:
        raise ValueError("needs a completed path without a zero-wealth violation")
    acct, s = res.account, costs.half_spread
    taxes = float(sum(res.taxes.values()))
    g = res.wealth_after_tax - res.contributed + acct.fees + acct.spread_cost + taxes
    g_trades = sum(t.gross / (1 - s) if t.side == "sell" else -t.gross / (1 + s)
                   for trades in acct.log.values() for t in trades)  # fmt: skip
    return {"paid": res.contributed, "gross_profit": g, "gross_profit_trades": g_trades,
            "fees": acct.fees, "spread": acct.spread_cost, "taxes": taxes,
            "wealth": res.wealth_after_tax}  # fmt: skip


def shapley(
    v: Mapping[frozenset[str], np.ndarray], players: Sequence[str]
) -> dict[str, np.ndarray]:
    """Shapley value of each player; v maps every subset of `players` to an array (any shape,
    e.g. the C0 grid or replicates x grid), and the result keeps that shape."""
    n, full = len(players), frozenset(players)
    subsets = [frozenset(c) for r in range(n + 1) for c in combinations(players, r)]
    if set(subsets) - set(v):
        raise ValueError("v must be given on every subset of the players")
    out = {}
    for i in players:
        rest = full - {i}
        out[i] = sum(
            factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
            * (np.asarray(v[s | {i}], dtype=float) - np.asarray(v[s], dtype=float))
            for s in subsets if s <= rest
        )  # fmt: skip
    return out
