"""One recorded policy run on one index path (docs/math/diagnostics.md §0-§5.1)."""

from __future__ import annotations

import numpy as np
import pytest

from project.evaluation.harness import Setting, wealth
from project.evaluation.realized import metrics, returns, run_recorded, window
from project.policies.miqp import P4Params
from project.simulator.tax import load_scale
from tests.evaluation.test_harness import store

SCALE = load_scale()
POLS = ["P0", "P1", "P2", "P3", "P4"]
ST = Setting(horizon=6, params={"P3": {"delta": 0.05},
                                "P4": {"params": P4Params(K=2, time_limit=30.0)}})  # fmt: skip


def test_wealth_equals_the_harness_on_the_same_path() -> None:
    s = store()
    ter = {c: 0.0015 for c in s.daily.columns}
    idx = np.arange(6)
    ref, _ = wealth(s, idx[None], POLS, [100.0, 2500.0], ST, ter, SCALE)
    for i, name in enumerate(POLS):
        for c, c0 in enumerate([100.0, 2500.0]):
            rep = run_recorded(s, idx, name, c0, ST, ter, SCALE)
            assert rep.wealth == ref[i, c, 0]


def test_series_weights_and_accounting() -> None:
    s = store()
    ter = {c: 0.0015 for c in s.daily.columns}
    idx = np.array([0, 1, 2, 5, 6, 7])
    p0, p2 = (run_recorded(s, idx, n, 1000.0, ST, ter, SCALE) for n in ("P0", "P2"))
    n = len(s.industries)
    assert p2.weights.shape == (6, n) and np.allclose(p2.weights.sum(axis=1), 1.0)
    assert np.isnan(p0.weights).all()  # P0 holds only the market ETF: no industry weights
    np.testing.assert_array_equal(p2.mu, s.mu["M5"][idx])
    assert list(p2.months) == [s.months[i] for i in idx]
    np.testing.assert_array_equal(p2.flows, [1100.0] + [100.0] * 5)
    t = p2.costs
    assert t["paid"] + t["gross_profit"] - t["fees"] - t["spread"] - t["taxes"] == pytest.approx(
        p2.wealth
    )
    r, r_pre = returns(p2), returns(p2, after_tax=False)
    np.testing.assert_array_equal(r[:-1], r_pre[:-1])  # only the last month differs
    assert r[-1] <= r_pre[-1]  # liquidation costs and terminal tax can only lower it


def test_metrics_and_windows() -> None:
    s = store()
    ter = {c: 0.0015 for c in s.daily.columns}
    rep = run_recorded(s, np.arange(8), "P2", 500.0, Setting(horizon=8), ter, SCALE)
    m = metrics(rep)
    assert all(np.isfinite(v) for v in m.values()) and m["paid"] == 500.0 + 8 * 100.0
    assert 0.0 <= m["mdd"] < 1.0 and m["twr"] <= m["twr_pre"]
    w = window(rep, "2012-03", "2012-05")
    r = returns(rep, after_tax=False)[2:5]
    assert w["months"] == 3 and w["cum"] == pytest.approx(np.prod(1 + r) - 1)
    with pytest.raises(ValueError, match="no path month"):
        window(rep, "2020-01", "2020-02")
