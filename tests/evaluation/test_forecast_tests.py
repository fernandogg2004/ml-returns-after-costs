"""Size and behaviour of DM, CW and the MCS by simulation (return_forecasting.md §7.5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from project.evaluation.forecast_tests import (
    clark_west,
    diebold_mariano,
    model_confidence_set,
    monthly_loss,
)

T = 284


def series(values: np.ndarray, n: int = 1) -> pd.Series:
    """values shaped (T*n,), rows ordered month-major; index (month, industry)."""
    months = pd.period_range("2000-01", periods=len(values) // n, freq="M")
    idx = pd.MultiIndex.from_product([months, range(n)], names=["month", "industry"])
    return pd.Series(values, index=idx)


def test_dm_hand_case_and_direction() -> None:
    y = series(np.array([1.0, 2.0, 3.0, 4.0]), n=2)
    np.testing.assert_allclose(monthly_loss(y, y * 0), [2.5, 12.5])
    rng = np.random.default_rng(0)
    truth = rng.normal(size=T)
    good = series(truth + rng.normal(0, 0.5, T))
    bad = series(truth + rng.normal(0, 1.0, T))
    y2 = series(truth)
    assert diebold_mariano(y2, bad, good)["p_one_sided"] < 0.01  # model 2 better → reject
    assert diebold_mariano(y2, good, bad)["p_one_sided"] > 0.99


def test_dm_size_under_equal_accuracy() -> None:
    rng = np.random.default_rng(1)
    reps = 1000
    rej = 0
    for _ in range(reps):
        y = rng.normal(size=T)
        common = rng.normal(size=T)  # correlated forecast errors, as in practice
        f1 = y + 0.7 * common + rng.normal(0, 0.7, T)
        f2 = y + 0.7 * common + rng.normal(0, 0.7, T)
        rej += int(diebold_mariano(series(y), series(f1), series(f2))["p_one_sided"] < 0.05)
    assert abs(rej / reps - 0.05) < 3 * math.sqrt(0.05 * 0.95 / reps) + 0.01


def test_cw_size_under_nested_null() -> None:
    """Small model: zero forecast. Big model: recursively estimated slope on an irrelevant x."""
    rng = np.random.default_rng(2)
    reps, burn = 600, 100
    rej = 0
    for _ in range(reps):
        n = T + burn
        x, y = rng.normal(size=n), rng.normal(size=n)
        sxy, sxx = np.cumsum(x * y), np.cumsum(x * x)
        beta = sxy[burn - 1 : n - 1] / sxx[burn - 1 : n - 1]  # estimated on data before t
        big = beta * x[burn:]
        rej += int(
            clark_west(series(y[burn:]), series(np.zeros(T)), series(big))["p_one_sided"] < 0.05
        )
    rate = rej / reps
    assert rate < 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)  # CW is at most mildly oversized
    assert rate > 0.01  # and not degenerate


def test_mcs_eliminates_clearly_worse_model_and_keeps_equals() -> None:
    rng = np.random.default_rng(3)
    base = rng.normal(1.0, 0.3, T) ** 2
    losses = pd.DataFrame(
        {
            "a": base + rng.normal(0, 0.05, T),
            "b": base + rng.normal(0, 0.05, T),
            "worse": base + 0.3 + rng.normal(0, 0.05, T),
        }
    )
    p = model_confidence_set(losses, n_boot=499)
    assert p["worse"] < 0.05 and p["a"] >= 0.10 and p["b"] >= 0.10
    assert p.max() == 1.0  # the last survivor has p = 1
