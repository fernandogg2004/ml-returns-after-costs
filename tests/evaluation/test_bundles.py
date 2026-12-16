"""Bundle store tests (evaluation.md §2, §4): blocks, origin alignment, index paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bundles import BLOCKS, block_months, make_store, path_from_indices

INDS = ["A", "B"]


def test_blocks_are_disjoint_consecutive_and_before_the_holdout() -> None:
    k, e = block_months("K"), block_months("E")
    assert len(k) == 143 and len(e) == 141 and k[-1] + 1 == e[0]
    assert e[-1] < pd.Period("2023-10", "M")  # holdout start (config/data_snapshot.yaml)
    assert BLOCKS["K"][0] == pd.Period("2000-02", "M")  # first month with an origin forecast


def synthetic(
    months: pd.PeriodIndex,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[pd.Period, np.ndarray], dict[str, pd.DataFrame]]:
    """Signals coded by origin: w*_A = origin's month number / 100, Sigma = origin month * I."""
    span = pd.period_range(months[0] - 1, months[-1], freq="M")
    days = [d for p in span for d in pd.bdate_range(p.start_time, p.end_time)]
    rng = np.random.default_rng(0)
    daily = pd.DataFrame(rng.normal(0, 0.01, (len(days), 3)), pd.DatetimeIndex(days),
                         [*INDS, "_MKT"])  # fmt: skip
    rows = []
    for o in span:
        wa = o.month / 100
        for model in ("M5", "M0"):
            rows += [{"origin": str(o), "model": model, "gamma": 5.0, "industry": "A", "w": wa},
                     {"origin": str(o), "model": model, "gamma": 5.0, "industry": "B",
                      "w": 1 - wa}]  # fmt: skip
    sigma = {o: o.month * np.eye(2) for o in span}
    mu = {"M5": pd.DataFrame({"A": [o.month for o in span], "B": 0.0}, index=span)}
    return daily, pd.DataFrame(rows), sigma, mu


def test_signals_come_from_the_previous_origin() -> None:
    months = pd.period_range("2012-01", "2012-06", freq="M")
    store = make_store(months, *synthetic(months))
    assert store.w_star[("M5", 5.0)][:, 0].tolist() == pytest.approx(
        [0.12, 0.01, 0.02, 0.03, 0.04, 0.05]
    )
    assert store.sigma[0, 0, 0] == 12 and store.sigma[1, 0, 0] == 1  # Jan uses Dec's Sigma
    assert store.mu["M5"][2, 0] == 2  # March uses February's forecast
    in_months = pd.DatetimeIndex(store.daily.index).to_period("M")
    assert set(in_months) == set(months)  # no daily data outside the block


def test_index_path_pairs_returns_and_signals_of_the_same_bundle() -> None:
    months = pd.period_range("2012-01", "2012-06", freq="M")
    daily, targets, sigma, mu = synthetic(months)
    store = make_store(months, daily, targets, sigma, mu)
    idx = np.array([3, 3, 0, 5])
    ter = {c: 0.0 for c in daily.columns}
    path, sig, m = path_from_indices(store, idx, ter, "M5", 5.0)
    assert path.n_months == 4
    np.testing.assert_allclose(sig.w_star, store.w_star[("M5", 5.0)][idx])
    np.testing.assert_allclose(m[:, 0], [3, 3, 0 + 12, 5])  # April, April, January, June origins
    # path month 2 takes January's daily returns: its first-day price move is January's first day
    jan = daily.loc[pd.DatetimeIndex(daily.index).to_period("M") == months[0]]
    p = path.prices[:, 0]
    k2 = int(path.first_day[2])
    assert p[k2] / p[k2 - 1] - 1 == pytest.approx(jan.iloc[0, 0])


def test_missing_targets_are_an_error() -> None:
    months = pd.period_range("2012-01", "2012-03", freq="M")
    daily, targets, sigma, mu = synthetic(months)
    with pytest.raises(ValueError, match="missing targets"):
        make_store(months, daily, targets[targets["origin"] != "2012-01"], sigma, mu)
    daily, targets, sigma, mu = synthetic(months)
    with pytest.raises(ValueError, match="missing forecasts"):
        make_store(months, daily, targets, sigma, {"M5": mu["M5"].iloc[2:]})
