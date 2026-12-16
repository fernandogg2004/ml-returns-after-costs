"""Tests for project.features.industry: hand cases and the truncation (no-future-data) property."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.features.industry import (
    beta,
    book_to_market,
    log_lagged,
    momentum,
    reversal,
    vol1,
    vol12,
)

M = pd.period_range("2000-01", periods=14, freq="M")


def test_momentum_skips_month_t_and_needs_11_returns() -> None:
    r = pd.DataFrame({"A": [0.01 * k for k in range(14)]}, index=M)
    mom = momentum(r)["A"]
    assert mom.iloc[:11].isna().all()  # row 11 is the first with 11 prior months
    expected = np.prod([1 + 0.01 * k for k in range(0, 11)]) - 1  # months 0..10 for t = 11
    assert mom.iloc[11] == pytest.approx(expected)
    r.iloc[5, 0] = np.nan
    assert momentum(r)["A"].iloc[11:].isna().iloc[:6].all()  # any missing month in window → NaN
    assert reversal(r)["A"].iloc[13] == pytest.approx(0.13)


def _daily(values_per_month: list[list[float]]) -> pd.DataFrame:
    idx: list[pd.Timestamp] = []
    vals: list[float] = []
    for k, month_vals in enumerate(values_per_month):
        days = pd.bdate_range(M[k].start_time, periods=len(month_vals))
        idx.extend(days)
        vals.extend(month_vals)
    return pd.DataFrame({"A": vals}, index=pd.DatetimeIndex(idx))


def test_vol1_hand_case_and_min_days() -> None:
    d = _daily([[0.01] * 20, [0.02] * 10])
    v = vol1(d)["A"]
    assert v.iloc[0] == pytest.approx(np.sqrt(20 * 0.01**2))
    assert np.isnan(v.iloc[1])  # only 10 days < 15


def test_vol12_monthly_units() -> None:
    d = _daily([[0.01] * 21] * 12)  # constant |r| = 1%: monthly vol = sqrt(21) * 1%
    v = vol12(d)["A"]
    assert v.iloc[:11].isna().all()
    assert v.iloc[11] == pytest.approx(np.sqrt(21) * 0.01)


def test_beta_recovers_exact_linear_relation() -> None:
    rng = np.random.default_rng(0)
    idx = pd.period_range("2000-01", periods=60, freq="M")
    mkt = pd.Series(rng.normal(0, 0.04, 60), index=idx)
    r = pd.DataFrame({"A": 0.002 + 1.3 * mkt, "B": -0.5 * mkt}, index=idx)
    b = beta(r, mkt)
    assert b.iloc[:35].isna().all().all()  # fewer than 36 observations
    np.testing.assert_allclose(b.iloc[59], [1.3, -0.5], atol=1e-12)


def test_book_to_market_july_rule_and_negative_book() -> None:
    be_me = pd.DataFrame(
        {"A": [0.5, 0.8], "B": [-0.1, np.nan]}, index=pd.PeriodIndex(["2005", "2006"], freq="Y")
    )
    months = pd.PeriodIndex(["2006-06", "2006-07", "2007-06"], freq="M")
    bm = book_to_market(be_me, months)
    assert bm["A"].tolist() == pytest.approx([0.5, 0.8, 0.8])  # June 2006 still uses 2005
    assert bm["B"].iloc[0] == pytest.approx(-0.1)  # negative book equity is kept (ranks lowest)
    assert np.isnan(bm["B"].iloc[1])  # genuinely missing stays missing


def test_log_lagged_zero_is_missing_and_lagged() -> None:
    n = pd.DataFrame({"A": [0.0, 10.0, 20.0]}, index=M[:3])
    out = log_lagged(n)["A"]
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[1])  # no lag source; 0 firms → NaN
    assert out.iloc[2] == pytest.approx(np.log(10.0))


def test_nonconsecutive_months_rejected() -> None:
    r = pd.DataFrame({"A": [0.0, 0.0]}, index=pd.PeriodIndex(["2000-01", "2000-03"], freq="M"))
    with pytest.raises(ValueError, match="consecutive"):
        momentum(r)


def test_truncation_invariance() -> None:
    """Row t computed from data up to t equals row t computed from the full sample."""
    rng = np.random.default_rng(1)
    idx = pd.period_range("2000-01", periods=48, freq="M")
    r = pd.DataFrame(rng.normal(0, 0.05, (48, 3)), index=idx, columns=list("ABC"))
    mkt = r.mean(axis=1)
    full_mom, full_beta = momentum(r), beta(r, mkt)
    for t in (11, 30, 47):
        cut = r.iloc[: t + 1]
        pd.testing.assert_series_equal(momentum(cut).iloc[-1], full_mom.iloc[t])
        pd.testing.assert_series_equal(beta(cut, mkt.iloc[: t + 1]).iloc[-1], full_beta.iloc[t])
