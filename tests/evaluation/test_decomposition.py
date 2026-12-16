"""Accounting identity and Shapley decomposition (docs/math/diagnostics.md §5, tests of §8)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from project.evaluation.decomposition import accounting, shapley
from project.simulator.engine import Account, Costs, Decision
from project.simulator.market import MarketPath
from project.simulator.run import run_path
from project.simulator.tax import load_scale
from tests.simulator.test_run import flat_then

SCALE = load_scale()
PLAYERS = ("fee", "spread", "tax")


def busy_policy(k: int, acct: Account, p: MarketPath) -> Decision:
    """Buys, a taxable sale, rebuys, plan instalments: every cost term is non-zero."""
    if k == 0:
        return Decision(buys={"A": 600.0, "B": 300.0})
    if k == 4:
        return Decision(sells={"A": 200.0}, buys={"B": 150.0})
    return Decision(plan={"A": 30.0, "B": 20.0})


@pytest.mark.parametrize("costs", [Costs(1.0, 0.5, 0.002), Costs(0.0, 0.0, 0.0)])
def test_accounting_identity_and_the_independent_gross_profit(costs: Costs) -> None:
    path = flat_then(30, 3, 1.6, assets=("A", "B"))
    res = run_path(path, busy_policy, 1000.0, 60.0, costs, SCALE)
    t = accounting(res, costs)
    assert t["taxes"] > 0 and (t["fees"] > 0) == (costs.fee > 0)
    assert t["gross_profit"] == pytest.approx(t["gross_profit_trades"], abs=1e-6)
    lhs = t["paid"] + t["gross_profit"] - t["fees"] - t["spread"] - t["taxes"]
    assert lhs == pytest.approx(t["wealth"], abs=1e-9)
    if costs.fee == 0 and costs.half_spread == 0:
        assert t["gross_profit"] == pytest.approx(t["wealth"] - t["paid"] + t["taxes"])


def test_accounting_refuses_a_violation() -> None:
    path = flat_then(3, 1, 1.0)
    res = run_path(path, lambda k, a, p: Decision(), 10.0, 0.0, Costs(), SCALE)
    res.violation = True
    with pytest.raises(ValueError, match="violation"):
        accounting(res, Costs())


def random_v(rng: np.random.Generator, shape: tuple[int, ...]) -> dict[frozenset[str], np.ndarray]:
    return {frozenset(c): rng.normal(size=shape)
            for r in range(4) for c in combinations(PLAYERS, r)}  # fmt: skip


def test_efficiency_on_arrays() -> None:
    """Proposition 4, elementwise over a (replicates x grid) array."""
    v = random_v(np.random.default_rng(0), (5, 10))
    phi = shapley(v, PLAYERS)
    np.testing.assert_allclose(sum(phi.values()), v[frozenset(PLAYERS)] - v[frozenset()])
    assert phi["fee"].shape == (5, 10)


def test_additive_value_gives_each_players_own_increment() -> None:
    inc = {"fee": 3.0, "spread": -1.0, "tax": 0.5}
    v = {frozenset(c): np.array(7.0 + sum(inc[p] for p in c))
         for r in range(4) for c in combinations(PLAYERS, r)}  # fmt: skip
    phi = shapley(v, PLAYERS)
    for p in PLAYERS:
        assert float(phi[p]) == pytest.approx(inc[p])


def test_symmetry_and_the_null_player() -> None:
    # fee and spread are interchangeable; tax never changes v
    def val(s: frozenset[str]) -> float:
        k = len(s & {"fee", "spread"})
        return [0.0, 2.0, 5.0][k]

    v = {frozenset(c): np.array(val(frozenset(c)))
         for r in range(4) for c in combinations(PLAYERS, r)}  # fmt: skip
    phi = shapley(v, PLAYERS)
    assert float(phi["fee"]) == pytest.approx(float(phi["spread"])) == pytest.approx(2.5)
    assert float(phi["tax"]) == 0.0


def test_order_dependence_that_shapley_removes() -> None:
    """With an interaction, one-at-a-time increments depend on the order; Shapley averages them."""
    v = {frozenset(c): np.array(4.0 if {"fee", "tax"} <= set(c) else 0.0)
         for r in range(4) for c in combinations(PLAYERS, r)}  # fmt: skip
    phi = shapley(v, PLAYERS)
    assert float(phi["fee"]) == float(phi["tax"]) == pytest.approx(2.0)  # fee first: 0, last: 4


def test_shapley_needs_every_subset() -> None:
    v = random_v(np.random.default_rng(1), (2,))
    del v[frozenset({"fee", "tax"})]
    with pytest.raises(ValueError, match="every subset"):
        shapley(v, PLAYERS)
