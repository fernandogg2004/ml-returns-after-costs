"""Tests for model adapters (return_forecasting.md §7.3): recovery, determinism, selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from project.models import adapters as A
from project.models.linear import ridge_path

SMALL_GRID: list[dict[str, Any]] = [
    {"num_leaves": 7, "min_data_in_leaf": 50, "learning_rate": 0.05, "feature_fraction": 1.0},
    {"num_leaves": 3, "min_data_in_leaf": 50, "learning_rate": 0.05, "feature_fraction": 1.0},
]


def synth(signal: str, months: int = 120, n: int = 49, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [pd.period_range("2000-01", periods=months, freq="M"), [f"I{k:02d}" for k in range(n)]],
        names=["month", "industry"],
    )
    k = len(idx)
    df = pd.DataFrame({f"z_{c}": rng.uniform(-1, 1, k) for c in A.CHARS}, index=idx)
    for c in ["vol12", "beta", "bm", "size", "nfirms"]:
        df[f"miss_{c}"] = 0.0
    for c in ["term", "def", "mvol"]:
        df[c] = rng.normal(size=k)
    if signal == "nonlinear":
        mu = 0.02 * np.sign(df["z_mom"]) * df["z_bm"]
    else:
        mu = 0.01 * df["z_mom"] - 0.005 * df["z_size"]
    df[A.TARGET] = mu + rng.normal(0, 0.03, k)
    return df


def blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.PeriodIndex(df.index.get_level_values("month"))
    cut1, cut2 = pd.Period("2006-12", "M"), pd.Period("2008-12", "M")
    return df.loc[m <= cut1], df.loc[(m > cut1) & (m <= cut2)], df.loc[m > cut2]


def oos(fit: Any, df: pd.DataFrame, **kw: Any) -> float:
    tr, va, te = blocks(df)
    pred, _ = fit(tr, va, te, **kw)
    return A.monthly_mse(te, pred.to_numpy())


def test_lightgbm_beats_ridge_on_nonlinear_signal() -> None:
    df = synth("nonlinear")
    assert oos(A.lightgbm, df, grid=SMALL_GRID, max_trees=400) < 0.97 * oos(A.ridge, df)


def test_ridge_not_worse_on_linear_signal() -> None:
    df = synth("linear")
    assert oos(A.ridge, df) <= 1.01 * oos(A.lightgbm, df, grid=SMALL_GRID, max_trees=400)


def test_lightgbm_is_deterministic() -> None:
    tr, va, te = blocks(synth("nonlinear"))
    p1, m1 = A.lightgbm(tr, va, te, grid=SMALL_GRID, max_trees=200)
    p2, m2 = A.lightgbm(tr, va, te, grid=SMALL_GRID, max_trees=200)
    assert np.array_equal(p1.to_numpy(), p2.to_numpy()) and m1["trees"] == m2["trees"]


def test_ridge_selects_lambda_with_lowest_validation_loss() -> None:
    tr, va, te = blocks(synth("linear"))
    _, meta = A.ridge(tr, va, te)
    x, y, _ = A._xy(tr, A.LINEAR_X)
    xv, _, dv = A._xy(va, A.LINEAR_X)
    losses = [A.monthly_mse(dv, f.predict(xv)) for f in ridge_path(x, y, A.RIDGE_GRID)]
    assert meta["param"] == A.RIDGE_GRID[int(np.argmin(losses))] and meta["n_configs"] == 13


def test_empty_validation_block_is_rejected() -> None:
    import pytest

    tr, va, te = blocks(synth("linear"))
    with pytest.raises(ValueError, match="no rows"):
        A.ridge(tr, va.iloc[0:0], te)


def test_benchmarks_and_missing_targets() -> None:
    df = synth("linear")
    df.loc[df.index[0], A.TARGET] = np.nan  # a missing label in training
    tr, va, te = blocks(df)
    z, _ = A.zero(tr, va, te)
    h, _ = A.hist_mean(tr, va, te)
    expected = pd.concat([tr, va])[A.TARGET].groupby(level="industry").mean()
    first = te.index.get_level_values("industry")[0]
    assert (z == 0).all() and h.iloc[0] == expected[first] and h.index.equals(te.index)
    o, _ = A.ols3(tr, va, te)
    e, meta = A.enet(tr, va, te, n_lambda=5)
    assert o.notna().all() and e.notna().all() and meta["n_configs"] == 15
