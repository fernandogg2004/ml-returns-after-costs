"""Half-spread estimator tests (docs/math/spreads.md §4-5), hand-computed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

from project.frictions.spread import group_estimate, one_way, scenarios

MONTHS = pd.period_range("2021-01", periods=5, freq="M")


def test_one_way_units_and_negative_rejected() -> None:
    x = one_way(pd.DataFrame({"A": [4.0, 6.0]}))
    assert x["A"].tolist() == pytest.approx([2e-4, 3e-4])  # 4 bp round trip = 2 bp = 0.0002
    with pytest.raises(ValueError, match="negative"):
        one_way(pd.DataFrame({"A": [1.0, -0.1]}))


def test_median_of_medians_and_quartiles_by_hand() -> None:
    x = pd.DataFrame(
        {
            "A": [1.0, 2.0, 3.0, 4.0, 100.0],  # median 3 (robust to the stressed month)
            "B": [5.0, 5.0, 6.0, np.nan, 7.0],  # median 5.5 over 4 usable months
            "C": [9.0, 8.0, 10.0, 9.0, 9.0],  # median 9
        },
        index=MONTHS,
    )
    g = group_estimate(x, ["A", "B", "C"], min_months=4)
    assert g.s == 5.5  # median of (3, 5.5, 9)
    assert g.n_months == {"A": 5, "B": 4, "C": 5}
    assert g.iqr_etfs == (4.25, 7.25)  # linear quartiles of (3, 5.5, 9)
    # monthly cross-ETF medians: 5, 5, 6, 6.5 (A=4, C=9), 9 -> quartiles 5 and 6.5
    assert g.iqr_months == (5.0, 6.5)
    single = group_estimate(x, ["A"], min_months=4)
    assert single.s == 3.0 and single.iqr_etfs is None and single.iqr_months == (2.0, 4.0)


def test_coverage_gate() -> None:
    x = pd.DataFrame({"A": [1.0, np.nan, np.nan, 2.0, 3.0]}, index=MONTHS)
    with pytest.raises(ValueError, match="coverage gate"):
        group_estimate(x, ["A"], min_months=4)
    with pytest.raises(ValueError, match="coverage gate"):  # an ISIN absent from the data
        group_estimate(x, ["A", "Z"], min_months=1)


@given(st.lists(st.floats(0, 50), min_size=3, max_size=30), st.floats(0.1, 10))
def test_scale_equivariance(vals: list[float], c: float) -> None:
    """Invariant: the estimator is a positive-homogeneous functional (medians commute with c>0),
    so a unit change cannot change conclusions."""
    x = pd.DataFrame({"A": vals, "B": vals[::-1]})
    assert group_estimate(c * x, ["A", "B"], 1).s == pytest.approx(
        c * group_estimate(x, ["A", "B"], 1).s
    )


def test_scenarios_structure() -> None:
    x = pd.DataFrame({"P": [2.0] * 5, "A": [4.0] * 5, "B": [6.0] * 5}, index=MONTHS)
    p0, ind = group_estimate(x, ["P"], 5), group_estimate(x, ["A", "B"], 5)
    sc = scenarios(p0, ind, p0, ind)
    assert sc["S0"] == {"P0": 0.0, "IND": 0.0}
    assert sc["S1"] == {"P0": 2.0, "IND": 5.0} and sc["S2"] == {"P0": 4.0, "IND": 10.0}


ROOT = Path(__file__).parents[2]


def test_frictions_yaml_matches_estimate_output() -> None:
    """The scenario values in config/frictions.yaml are a copy of the script's output."""
    fr = yaml.safe_load((ROOT / "config/frictions.yaml").read_text(encoding="utf-8"))
    est = yaml.safe_load((ROOT / "experiments/spread/estimate.yaml").read_text(encoding="utf-8"))
    assert fr["broker"]["spread"]["scenarios"] == est["scenarios"]
