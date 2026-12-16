"""Tests for realized variance, EWMA and HAR-RV (risk_models.md §2, §6.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.risk.volatility import (
    ewma_month_end,
    har_design,
    har_forecasts,
    realized_variance,
    trailing_demeaned,
)


def test_trailing_demeaning_uses_past_only() -> None:
    idx = pd.bdate_range("2000-01-03", periods=6)
    r = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]}, index=idx)
    eps = trailing_demeaned(r, window=3)["A"]
    assert eps.iloc[:3].isna().all()
    assert eps.iloc[3] == pytest.approx(4.0 - 2.0)  # mean of days 0..2
    assert eps.iloc[4] == pytest.approx(5.0 - 3.0)  # day 5's 100 does not leak backwards


def test_realized_variance_hand_case() -> None:
    idx = pd.bdate_range("2000-01-03", periods=20)
    eps = pd.DataFrame({"A": [0.01] * 20}, index=idx)
    rv = realized_variance(eps)
    assert rv["A"].iloc[0] == pytest.approx(20 * 1e-4)
    assert np.isnan(realized_variance(eps.iloc[:10])["A"].iloc[0])  # < 15 days


def test_ewma_recursion_and_month_end() -> None:
    idx = pd.bdate_range("2000-01-31", periods=3)  # Jan 31, Feb 1, Feb 2
    eps = pd.Series([0.02, 0.0, 0.01], index=idx)
    out = ewma_month_end(eps, lam=0.9, init_days=1)
    s0 = 0.02**2
    jan = 0.9 * s0 + 0.1 * 0.02**2
    feb = 0.9 * (0.9 * jan + 0.1 * 0.0) + 0.1 * 0.01**2
    assert out.iloc[0] == pytest.approx(jan) and out.iloc[1] == pytest.approx(feb)


def simulate_har(n: int, b: tuple[float, float, float, float], seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    rv = np.full(n + 200, 0.002)
    for t in range(12, n + 199):
        mean3, mean12 = rv[t - 2 : t + 1].mean(), rv[t - 11 : t + 1].mean()
        rv[t + 1] = b[0] + b[1] * rv[t] + b[2] * mean3 + b[3] * mean12 + rng.normal(0, 0.0002)
    return pd.Series(rv[200:], index=pd.period_range("1900-01", periods=n, freq="M"))


def test_har_recovers_coefficients_and_is_point_in_time() -> None:
    b = (0.0002, 0.3, 0.3, 0.3)
    rv = simulate_har(3000, b, seed=0)
    x = har_design(rv).iloc[:-1]
    y = rv.shift(-1).iloc[:-1]
    ok = x.notna().all(axis=1)
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(int(ok.sum())), x[ok]]), y[ok], rcond=None)
    np.testing.assert_allclose(coef, b, atol=0.06)  # OLS consistency on a long sample
    fc, floored = har_forecasts(rv.iloc[:400], window=120)
    assert floored == 0 and fc.notna().sum() > 0
    fc_cut, _ = har_forecasts(rv.iloc[:300], window=120)  # truncate the future
    common = fc_cut.dropna().index
    pd.testing.assert_series_equal(fc_cut.loc[common], fc.loc[common])


def test_har_floor_and_consecutive_months() -> None:
    rv = pd.Series(
        np.linspace(0.01, -0.01, 200), index=pd.period_range("1900-01", periods=200, freq="M")
    )
    fc, floored = har_forecasts(rv, window=120, floor=1e-6)
    assert floored > 0 and (fc.dropna() >= 1e-6).all()
    gappy = rv.drop(rv.index[5])
    with pytest.raises(ValueError, match="consecutive"):
        har_design(gappy)
