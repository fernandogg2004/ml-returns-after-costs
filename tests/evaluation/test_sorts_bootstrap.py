"""Tests for the stationary bootstrap, HAC OLS, quintile sorts and the MR test (spec §6.5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bootstrap import hac_ols, stationary_indices
from project.evaluation.sorts import factor_alpha, mr_test, quintile_returns


def test_stationary_indices_range_and_block_length() -> None:
    rng = np.random.default_rng(0)
    idx = stationary_indices(300, 8.0, 400, rng)
    assert idx.shape == (400, 300) and idx.min() >= 0 and idx.max() < 300
    # Share of steps that start a new block ≈ 1/mean_block (a new block can rarely continue).
    breaks = (np.diff(idx, axis=1) % 300 != 1).mean()
    assert breaks == pytest.approx(1 / 8, abs=0.01)
    with pytest.raises(ValueError):
        stationary_indices(10, 0.5, 1, rng)
    with pytest.raises(ValueError):
        stationary_indices(10, 2.0, 1, rng, length=0)


def test_hac_ols_lag0_equals_white_hc0() -> None:
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])
    y = x @ np.array([0.1, 0.5, -0.2]) + rng.normal(size=200) * (1 + np.abs(x[:, 1]))
    coef, se = hac_ols(y, x, lag=0)
    u = y - x @ coef
    xtx_inv = np.linalg.inv(x.T @ x)  # fine in a test: 3x3, well conditioned
    white = xtx_inv @ (x.T * u**2) @ x @ xtx_inv
    np.testing.assert_allclose(se, np.sqrt(np.diag(white)), rtol=1e-10)


def test_quintile_assignment_sizes_and_ties() -> None:
    month = pd.Period("2000-01", "M")
    names = [f"i{k:02d}" for k in range(49)]
    sig = [0.0] * 49  # all tied: order falls back to industry code
    idx = pd.MultiIndex.from_product([[month], names], names=["month", "industry"])
    df = pd.DataFrame({"s": sig, "y": np.arange(49, dtype=float)}, index=idx)
    q = quintile_returns(df, "s", "y").iloc[0]
    # positions 0-9 → Q1 ... 40-48 → Q5 (9 members): means of 0..9, ..., 40..48
    np.testing.assert_allclose(q.to_numpy(), [4.5, 14.5, 24.5, 34.5, 44.0])


def _quintiles(rng: np.random.Generator, means: list[float], t: int = 284) -> pd.DataFrame:
    common = rng.normal(0, 0.04, t)[:, None]  # common market move cancels in differences
    data = common + np.array(means)[None, :] + rng.normal(0, 0.02, (t, 5))
    return pd.DataFrame(data, columns=[f"Q{j}" for j in range(1, 6)])


def test_mr_test_size_and_power() -> None:
    rng = np.random.default_rng(3)
    reps = 200
    flat = [mr_test(_quintiles(rng, [0.0] * 5), 5.0, 299, seed=k)[1] < 0.05 for k in range(reps)]
    steep = [0.0, 0.004, 0.008, 0.012, 0.016]
    power = [mr_test(_quintiles(rng, steep), 5.0, 299, seed=k)[1] < 0.05 for k in range(reps)]
    assert np.mean(flat) < 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)  # size ≤ α (least favorable)
    assert np.mean(power) > 0.8


def test_factor_alpha_recovers_intercept() -> None:
    rng = np.random.default_rng(4)
    idx = pd.period_range("2000-01", periods=600, freq="M")
    f = pd.DataFrame(rng.normal(0, 0.04, (600, 3)), index=idx, columns=["MKT", "SMB", "HML"])
    ls = 0.003 + f @ np.array([0.2, -0.1, 0.3]) + rng.normal(0, 0.005, 600)
    out = factor_alpha(pd.Series(ls, index=idx), f)
    assert abs(out["alpha"] - 0.003) < 3 * out["se"] and out["n"] == 600
