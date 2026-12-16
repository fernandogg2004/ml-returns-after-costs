"""Tests for project.data.currency (data_layer.md §3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from project.data.currency import (
    daily_eur_returns,
    daily_x_on_us_days,
    eur_per_usd,
    from_percent,
    monthly_eur_returns,
    monthly_fx,
)

M = pd.period_range("2020-01", periods=3, freq="M")


def test_constant_fx_leaves_returns_unchanged() -> None:
    r = pd.DataFrame({"A": [0.01, -0.02, 0.03]}, index=M)
    x = pd.Series(0.9, index=M)
    out = monthly_eur_returns(r, x)
    assert np.isnan(out["A"].iloc[0])  # no X_{t-1} for the first month
    np.testing.assert_allclose(out["A"].iloc[1:], r["A"].iloc[1:], rtol=0, atol=1e-15)


def test_hand_case_usd_depreciation() -> None:
    # S: 1.00 → 1.25 USD/EUR, so X: 1.00 → 0.80 EUR/USD. A flat USD asset loses 20% in EUR.
    x = eur_per_usd(pd.Series([1.00, 1.25], index=M[:2]))
    r = pd.DataFrame({"A": [0.0, 0.0], "B": [0.0, 0.10]}, index=M[:2])
    out = monthly_eur_returns(r, x)
    assert out["A"].iloc[1] == pytest.approx(-0.20)
    assert out["B"].iloc[1] == pytest.approx(1.10 * 0.80 - 1)  # = -0.12


def test_units_and_month_end_fixing() -> None:
    assert from_percent(pd.DataFrame({"A": [2.23]}))["A"].iloc[0] == pytest.approx(0.0223)
    ecb = pd.Series(
        [1.0, 2.0, 3.0], index=pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"])
    )
    # Ordinary month-end: the US trades on 31 Jan, so X_Jan is the 31 Jan fixing.
    us = pd.DatetimeIndex(pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"]))
    xm = monthly_fx(ecb, us)
    assert list(xm.index) == [pd.Period("2020-01", "M"), pd.Period("2020-02", "M")]
    assert list(xm) == [2.0, 3.0]
    # Memorial-Day-type month-end: the ECB fixes 31 Jan but the US is closed. The 31 Jan
    # move belongs to February, so X_Jan is the fixing at the last US day (30 Jan).
    us_holiday = pd.DatetimeIndex(pd.to_datetime(["2020-01-30", "2020-02-03"]))
    assert list(monthly_fx(ecb, us_holiday)) == [1.0, 3.0]


def test_nonconsecutive_months_rejected() -> None:
    r = pd.DataFrame({"A": [0.0, 0.0]}, index=pd.PeriodIndex(["2020-01", "2020-03"], freq="M"))
    with pytest.raises(ValueError, match="consecutive"):
        monthly_eur_returns(r, pd.Series(1.0, index=r.index))


def test_daily_forward_fill_and_holiday_attribution() -> None:
    # ECB: fixes Mon-Wed and Fri; no fixing Thu (TARGET holiday). US: trades Mon, Tue, Thu, Fri
    # (US holiday Wed). Wednesday's FX move must land on Thursday; Thursday reuses Wed's fix.
    ecb = pd.Series(
        [1.00, 1.10, 1.21, 1.331],
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"]),
    )
    us = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"]))
    out = daily_eur_returns(pd.DataFrame({"A": 0.0}, index=us), ecb)["A"]
    np.testing.assert_allclose(out.iloc[1:], [0.10, 0.10, 0.10])  # growth of X per US day
    with pytest.raises(ValueError, match="older than"):
        daily_x_on_us_days(ecb, pd.DatetimeIndex(pd.to_datetime(["2024-01-05", "2024-01-20"])))


@settings(max_examples=50, deadline=None)
@given(
    r=st.lists(st.floats(-0.2, 0.2), min_size=3, max_size=40),
    s=st.lists(st.floats(0.8, 1.6), min_size=3, max_size=40),
)
def test_daily_compounding_telescopes_to_fx_ratio(r: list[float], s: list[float]) -> None:
    """Π(1+r^EUR_d) = Π(1+r^USD_d) · X_end/X_start exactly, when every US day has a fixing."""
    n = min(len(r), len(s))
    days = pd.bdate_range("2021-03-01", periods=n)
    x = eur_per_usd(pd.Series(s[:n], index=days))
    usd = pd.DataFrame({"A": r[:n]}, index=days)
    eur = daily_eur_returns(usd, x)["A"].iloc[1:]
    lhs = float(np.prod(1.0 + eur.to_numpy()))
    rhs = float(np.prod(1.0 + np.array(r[1:n])) * x.iloc[-1] / x.iloc[0])
    assert lhs == pytest.approx(rhs, rel=1e-12)


@settings(max_examples=50, deadline=None)
@given(
    # Returns on a 0.01% grid, matching French's published precision. The lemma is exact in
    # real arithmetic, but in floating point (1 + r) absorbs differences below ~1e-16, which can
    # create ties (hypothesis found r = [0, -1.2e-208]). Data resolution is far above that.
    bp=st.lists(st.integers(-5000, 5000), min_size=2, max_size=49, unique=True),
    g=st.floats(0.5, 2.0),
)
def test_demeaned_eur_is_common_multiple_of_demeaned_usd(bp: list[int], g: float) -> None:
    """Pre-registration §1.2 lemma: r~^EUR = (X_t/X_{t-1}) r~^USD, so ranks are identical."""
    usd = np.array(bp) / 1e4
    eur = (1.0 + usd) * g - 1.0
    np.testing.assert_allclose(eur - eur.mean(), g * (usd - usd.mean()), atol=1e-12)
    assert (np.argsort(eur) == np.argsort(usd)).all()
