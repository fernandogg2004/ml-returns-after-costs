"""Tests for the market path (simulator.md §1-2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.simulator.market import TRADING_DAYS, build_path


def daily(days: list[str], values: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.DatetimeIndex(pd.to_datetime(days)))


def test_prices_compound_returns_with_ter_drag() -> None:
    d = daily(
        ["2010-03-01", "2010-03-02", "2010-03-03"], {"A": [0.01, -0.02, 0.03], "B": [0.0] * 3}
    )
    path = build_path(d, [pd.Period("2010-03", "M")], {"A": 0.0, "B": 0.0015})
    np.testing.assert_allclose(path.prices[:, 0], np.cumprod([1.01, 0.98, 1.03]))
    assert path.price(2, "B") == pytest.approx((1 - 0.0015) ** (3 / TRADING_DAYS))


def test_calendar_dates_plan_day_and_clamping() -> None:
    # Source January 2011: trading days 3, 4, 31 (day 2 is a Sunday -> plan day is the 3rd).
    d = daily(["2011-01-03", "2011-01-04", "2011-01-31"], {"A": [0.0, 0.0, 0.0]})
    path = build_path(
        d, [pd.Period("2011-01", "M")] * 2, {"A": 0.0}, start=pd.Period("2001-01", "M")
    )
    # month 0 -> January 2001 (dates kept); month 1 -> February 2001 (31st clamped to 28th)
    assert list(path.dates.strftime("%Y-%m-%d")) == [
        "2001-01-03", "2001-01-04", "2001-01-31", "2001-02-03", "2001-02-04", "2001-02-28",
    ]  # fmt: skip
    assert list(path.first_day) == [0, 3] and list(path.last_day) == [2, 5]
    assert list(path.plan_day) == [0, 3]  # first trading day with day-of-month >= 2
    p16 = build_path(d, [pd.Period("2011-01", "M")], {"A": 0.0}, plan_dom=16)
    assert list(p16.plan_day) == [2]  # day 31 is the first on/after the 16th
    assert path.dates.is_monotonic_increasing and list(path.month) == [0, 0, 0, 1, 1, 1]


def test_reused_source_month_repeats_returns() -> None:
    d = daily(["2012-05-01", "2012-05-02"], {"A": [0.1, -0.1]})
    path = build_path(d, [pd.Period("2012-05", "M")] * 2, {"A": 0.0})
    np.testing.assert_allclose(path.prices[:, 0], np.cumprod([1.1, 0.9, 1.1, 0.9]))


def test_rejects_missing_data() -> None:
    d = daily(["2012-05-01", "2012-05-02"], {"A": [0.1, np.nan]})
    with pytest.raises(ValueError, match="missing returns"):
        build_path(d, [pd.Period("2012-05", "M")], {"A": 0.0})
    with pytest.raises(ValueError, match="no trading days"):
        build_path(d, [pd.Period("2012-06", "M")], {"A": 0.0})
