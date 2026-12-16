"""Synthetic world tests (evaluation.md §9.4): moments, signal-return pairing, store validity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bundles import path_from_indices
from project.evaluation.synthetic import World


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    return (1 + df).groupby(pd.DatetimeIndex(df.index).to_period("M")).prod() - 1


def test_monthly_moments_and_market() -> None:
    world = World()
    store = world.draw(np.random.default_rng(0), 3000)
    m = monthly(store.daily).to_numpy()
    ind = m[:, :-1]
    # compounding daily Gaussian returns: monthly mean ~ mu0 (+ tiny convexity), vol ~ 5%
    assert ind.mean() == pytest.approx(world.mu0, abs=0.002)
    assert ind.std() == pytest.approx(world.vol, rel=0.05)
    c = np.corrcoef(ind.T)
    assert c[np.triu_indices(world.n, 1)].mean() == pytest.approx(world.rho, abs=0.03)
    np.testing.assert_allclose(store.daily["_MKT"], store.daily.iloc[:, :-1].mean(axis=1))


def test_signal_predicts_the_same_months_returns() -> None:
    """The forecast is paired with its own month: regression slope of returns on signal ~ 1."""
    world = World(beta=0.01)
    store = world.draw(np.random.default_rng(1), 2000)
    r = monthly(store.daily).to_numpy()[:, :-1]
    f = store.mu["M5"]
    slope = ((f - f.mean(1, keepdims=True)) * (r - r.mean(1, keepdims=True))).sum() / (
        (f - f.mean(1, keepdims=True)) ** 2
    ).sum()
    assert slope == pytest.approx(1.0, abs=0.1)


def test_store_feeds_the_simulator_and_targets_sum_to_one() -> None:
    store = World().draw(np.random.default_rng(2), 24)
    assert np.allclose(store.w_star[("M5", 5.0)].sum(axis=1), 1.0)
    ter = {c: 0.0 for c in store.daily.columns}
    path, sig, mu = path_from_indices(store, np.arange(12), ter, "M5", 5.0)
    assert path.n_months == 12 and sig.sigma.shape == (12, 10, 10) and mu.shape == (12, 10)
