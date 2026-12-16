"""Dashboard loaders: shapes, the grid, and spot values that the
result notes report, so a loader that reads the wrong field fails here."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "app"))
import results as dd  # type: ignore[import-not-found]

GRID = [50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000]


def test_grid_is_the_preregistered_one() -> None:
    assert dd.grid() == GRID


def test_bands_h5_lower_ends_match_confirmatory_note() -> None:
    b = dd.bands()
    assert len(b) == 30
    h5 = b[b.comparison == "P3-P1"].set_index("c0")
    assert round(h5.loc[50, "lower"]) == 1412 and round(h5.loc[10000, "lower"]) == 377
    assert h5["excludes_zero"].tolist() == [True] * 8 + [False] * 2
    assert not b[b.hypothesis == "H4"]["excludes_zero"].any()
    assert not b["dropped_from_max"].any()  # no degenerate grid point (confirmatory note)


def test_shares_use_the_money_paid_in() -> None:
    b = dd.bands().set_index(["comparison", "c0"])
    assert b.loc[("P2-P0", 50), "delta_pct"] == pytest.approx(-7.4, abs=0.05)  # note: -7.4%
    assert b.loc[("P3-P1", 50000), "delta_pct"] == pytest.approx(88.3, abs=0.05)


def test_ce_p4_transfer_and_voi_shapes() -> None:
    assert len(dd.ce()) == 40
    assert set(dd.p4()["c0"]) == {1000, 10000, 50000}
    t = dd.transfer()
    assert set(t.policy) == {"P1", "P2", "P3", "target w*"} and len(t) == 40
    v = dd.voi().set_index(["policy", "c0"])
    assert round(v.loc[("P2", 1000), "delta"]) == 1309  # secondary note: 1,309


def test_shapley_fee_share_and_total() -> None:
    s = dd.shapley("P3-P1").set_index(["part", "c0"])
    assert round(s.loc[("€1 order fee", 1000), "delta"]) == 1616
    assert round(s.loc[("total", 1000), "delta"]) == 8278


def test_scenarios_at_one_capital() -> None:
    s = dd.scenarios(1000.0)
    assert len(s) == 22 * 3 and s.scenario.iloc[0] == "R0"
    r0 = s[(s.scenario == "R0") & (s.comparison == "P3-P1")].iloc[0]
    assert r0.delta_pct > 0 and r0.lower_pct < r0.delta_pct < r0.upper_pct


def test_holdout_wealth_and_commit() -> None:
    h = dd.holdout().set_index(["policy", "c0"])
    assert round(h.loc[("P0", 1000), "wealth"]) == 6035  # holdout note
    assert dd.commit(dd.CONF) == "1ff6252"
