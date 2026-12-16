"""Tests for project.features.normalize."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.features.normalize import impute_with_indicator, rank_normalize

IDX = pd.period_range("2000-01", periods=1, freq="M")


def frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame([values], index=IDX, columns=[f"i{k}" for k in range(len(values))])


def everywhere(x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(True, index=x.index, columns=x.columns)


def test_hand_case_ties_missing_and_universe() -> None:
    x = frame([3.0, 1.0, 1.0, np.nan, 10.0])
    u = everywhere(x)
    u.iloc[0, 4] = False  # i4 is outside U_t: excluded from ranks even though observed
    z = rank_normalize(x, u).iloc[0]
    # Inside U_t and non-missing: [3, 1, 1] → ranks [3, 1.5, 1.5], N = 3 → z = [1, -0.5, -0.5]
    np.testing.assert_allclose(z.iloc[:3], [1.0, -0.5, -0.5])
    assert np.isnan(z["i3"]) and np.isnan(z["i4"])
    filled, miss = impute_with_indicator(rank_normalize(x, u), u)
    assert filled.iloc[0].iloc[3] == 0.0 and miss.iloc[0].iloc[3] == 1.0  # missing in U → 0, flag
    assert np.isnan(filled.iloc[0].iloc[4]) and np.isnan(miss.iloc[0].iloc[4])  # outside U


def test_single_value_maps_to_midpoint_and_labels_checked() -> None:
    x = frame([5.0, np.nan])
    assert rank_normalize(x, everywhere(x)).iloc[0].iloc[0] == 0.0
    with pytest.raises(ValueError, match="identical labels"):
        rank_normalize(x, everywhere(frame([1.0, 2.0, 3.0])))


values = st.lists(st.one_of(st.none(), st.integers(-1000, 1000)), min_size=2, max_size=49).filter(
    lambda v: sum(a is not None for a in v) >= 2
)


@settings(max_examples=100, deadline=None)
@given(v=values)
def test_range_mean_zero_and_monotone_invariance(v: list[int | None]) -> None:
    x = frame([np.nan if a is None else float(a) for a in v])
    u = everywhere(x)
    z = rank_normalize(x, u).iloc[0].dropna()
    assert z.between(-1.0, 1.0).all()
    assert abs(z.mean()) < 1e-12  # average ranks preserve the rank sum, even with ties
    # Strictly increasing transform (e.g. exp, or log vs raw for positives) leaves z unchanged.
    xt = pd.DataFrame(np.exp(x.to_numpy() / 1000.0), index=x.index, columns=x.columns)
    zt = rank_normalize(xt, u).iloc[0].dropna()
    pd.testing.assert_series_equal(z, zt)
