"""H3 inputs (h3_deep_volatility.md §4, V1, V3) and the margin of Proposition 1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.risk import deep_data as D
from project.risk.volatility import realized_variance

DAYS = pd.bdate_range("2000-01-03", "2002-06-28")


def panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = pd.DataFrame(0.01 * rng.standard_normal((len(DAYS), 3)), DAYS, ["A", "B", "C"])
    e.loc[pd.Timestamp("2000-09-01") > DAYS, "C"] = np.nan  # C starts later
    return e


def test_window_scale_and_target_by_hand() -> None:
    e = panel()
    s = D.build(e, realized_variance(e), pd.period_range("2001-06", "2001-06", freq="M"))
    assert list(s.industry) == ["A", "B"]  # C lacks a full 252-day window in June 2001
    end = DAYS[pd.Timestamp("2001-06-30") >= DAYS]
    a = e.loc[end, "A"].to_numpy()
    s2 = np.mean(a[-252:] ** 2)
    assert s.s2[0] == pytest.approx(s2)
    assert s.x[0, :, 0] == pytest.approx((a[-126:] / np.sqrt(s2)).astype(np.float32))
    assert s.x[0, :, 1] == pytest.approx(np.abs(s.x[0, :, 0]))
    july = e.loc[DAYS.to_period("M") == pd.Period("2001-07", "M"), "A"]
    assert s.rv_next[0] == pytest.approx(float((july**2).sum())) and s.n_next[0] == len(july)


def test_v1_nothing_after_the_origin_enters_the_inputs() -> None:
    e, origins = panel(), pd.period_range("2001-03", "2002-04", freq="M")
    full = D.build(e, realized_variance(e), origins)
    for t in origins[::4]:
        cut = e.loc[: t.end_time]
        later = e.copy()
        later.loc[later.index > t.end_time] = 99.0  # any future change
        for src in (cut, later):
            s = D.build(src, realized_variance(src), pd.PeriodIndex([t]))
            k = full.origin == t
            assert np.array_equal(s.x, full.x[k]) and np.array_equal(s.s2, full.s2[k])


def test_v3_scaling_returns_scales_s2_and_leaves_inputs() -> None:
    e, origins = panel(), pd.period_range("2001-03", "2002-04", freq="M")
    a = D.build(e, realized_variance(e), origins)
    b = D.build(7.0 * e, realized_variance(7.0 * e), origins)
    assert np.allclose(a.x, b.x, atol=1e-6) and np.allclose(b.s2, 49.0 * a.s2)
    assert np.allclose(b.rv_next, 49.0 * a.rv_next, equal_nan=True)


def test_qlike_and_margin() -> None:
    assert D.qlike(np.array([2.0]), np.array([2.0]))[0] == 0.0
    assert D.qlike_excess(0.2) == pytest.approx(0.01565, abs=1e-5)
    # Proposition 1 by simulation: E[QLIKE(h)] - E[QLIKE(sigma^2)] = f(kappa) for any RV law
    rng = np.random.default_rng(1)
    rv = rng.gamma(2.0, 0.5, 400_000)  # E[RV] = 1
    gap = D.qlike(rv, np.full_like(rv, 1.2)).mean() - D.qlike(rv, np.ones_like(rv)).mean()
    assert gap == pytest.approx(D.qlike_excess(0.2), abs=5e-4)
