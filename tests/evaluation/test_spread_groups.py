"""Per-policy half-spread (docs/math/evaluation.md §6.2, Proposition 3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st_

from project.evaluation.harness import Setting, check_group, costs_for, wealth
from project.evaluation.load import scenario_costs
from project.simulator.engine import Costs
from tests.evaluation.test_harness import SCALE, store

S = store()
TER = {c: 0.0015 for c in S.daily.columns}
PATHS = np.array([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]])
BASE = Setting(horizon=6, params={"P3": {"delta": 0.05}}, costs=Costs(1.0, 0.0, 0.001))
POL = ["P0", "P1", "P2", "P3"]


def w(st: Setting) -> np.ndarray:
    return wealth(S, PATHS, POL, [100.0, 2500.0], st, TER, SCALE)[0]


def test_costs_for_switches_only_p0() -> None:
    st = replace(BASE, p0_half_spread=0.0002)
    assert costs_for("P0", st) == Costs(1.0, 0.0, 0.0002)
    assert all(costs_for(n, st) is st.costs for n in ("P1", "P2", "P3", "P4"))
    assert costs_for("P0", BASE) is BASE.costs  # None -> earlier behaviour


def test_equal_spreads_reproduce_the_scalar_run() -> None:
    np.testing.assert_array_equal(w(BASE), w(replace(BASE, p0_half_spread=0.001)))


def test_p0_spread_moves_p0_only_and_matches_a_scalar_p0_run() -> None:
    base, split = w(BASE), w(replace(BASE, p0_half_spread=0.0002))
    np.testing.assert_array_equal(split[1:], base[1:])  # P1-P3 untouched
    scalar = w(replace(BASE, costs=Costs(1.0, 0.0, 0.0002)))
    np.testing.assert_array_equal(split[0], scalar[0])
    assert (split[0] > base[0]).all()  # a smaller spread leaves P0 strictly richer


@settings(max_examples=15, deadline=None)
@given(st_.floats(0.0, 0.01), st_.floats(0.0, 0.01))
def test_p0_wealth_non_increasing_in_its_spread(s1: float, s2: float) -> None:
    lo, hi = sorted((s1, s2))
    one = wealth(S, PATHS[:1], ["P0"], [500.0], replace(BASE, p0_half_spread=lo), TER, SCALE)[0]
    two = wealth(S, PATHS[:1], ["P0"], [500.0], replace(BASE, p0_half_spread=hi), TER, SCALE)[0]
    assert two[0, 0, 0] <= one[0, 0, 0]


def test_check_group() -> None:
    check_group("P0", ["_MKT"])
    check_group("P2", ["A", "B"])
    check_group("P1", [])
    with pytest.raises(AssertionError, match="spread group"):
        check_group("P0", ["_MKT", "A"])
    with pytest.raises(AssertionError, match="spread group"):
        check_group("P3", ["A", "_MKT"])


def test_scenario_costs_reads_frictions_yaml() -> None:
    b = yaml.safe_load(Path("config/frictions.yaml").read_text("utf-8"))["broker"]
    for name, sc in b["spread"]["scenarios"].items():
        costs, p0 = scenario_costs(name)
        assert (costs.half_spread, p0) == (sc["IND"], sc["P0"])
        assert costs.fee == b["fee_regular_order"]["value"] and costs.plan_fee == 0.0
    assert scenario_costs("S1", "plan_fee_1")[0].plan_fee == 1.0
    with pytest.raises(KeyError, match="unknown spread scenario"):
        scenario_costs("S9")
