"""Risk-adjusted TC (docs/math/diagnostics.md §4, tests of §8; evaluation.md §8 example)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.evaluation.transfer import (
    WeightRecorder,
    cap_weights,
    minvar_weights,
    monthly_tc,
    transfer_coefficient,
)
from project.simulator.engine import Account, Costs, Decision
from project.simulator.market import MarketPath
from project.simulator.run import run_path
from project.simulator.tax import load_scale
from tests.simulator.test_run import flat_then


def spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n))
    return a @ a.T + 0.1 * np.eye(n)


def test_cholesky_form_equals_the_symmetric_root_form() -> None:
    """Lemma 3, on random SPD matrices."""
    rng = np.random.default_rng(0)
    for n in (2, 5, 49):
        s, dw, alpha = spd(rng, n), rng.normal(size=n), rng.normal(size=n)
        lam, q = np.linalg.eigh(s)
        x, y = (q * np.sqrt(lam)) @ q.T @ dw, (q / np.sqrt(lam)) @ q.T @ alpha
        sym = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
        assert transfer_coefficient(dw, alpha, s) == pytest.approx(sym, abs=1e-10)


def test_bounds_and_the_equality_case() -> None:
    """Lemma 2: |TC| <= 1, and TC = +-1 iff dw is a multiple of Sigma^{-1} alpha."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        s, dw, alpha = spd(rng, 6), rng.normal(size=6), rng.normal(size=6)
        assert abs(transfer_coefficient(dw, alpha, s)) <= 1 + 1e-12
    s, alpha = spd(rng, 6), rng.normal(size=6)
    mv = np.linalg.solve(s, alpha)  # test only: the unconstrained mean-variance direction
    assert transfer_coefficient(2.5 * mv, alpha, s) == pytest.approx(1.0)
    assert transfer_coefficient(-0.1 * mv, alpha, s) == pytest.approx(-1.0)


def test_weight_correlation_is_not_exposure() -> None:
    """The worked example of evaluation.md §8."""
    s = np.array([[1, 0.9, 0], [0.9, 1, 0], [0, 0, 1.0]])
    alpha = np.array([1.0, 0.0, 0.0])
    a, b = np.array([1.0, -1.0, 0.0]), np.array([1.0, -0.6, -0.4])
    assert np.corrcoef(a, b)[0, 1] == pytest.approx(0.918, abs=1e-3)
    assert transfer_coefficient(a, alpha, s) == pytest.approx(0.975, abs=1e-3)
    assert transfer_coefficient(b, alpha, s) == pytest.approx(0.657, abs=1e-3)
    assert (a @ s @ a, b @ s @ b) == pytest.approx((0.20, 0.44))


def test_tc_is_dimensionless_and_nan_without_a_position() -> None:
    rng = np.random.default_rng(2)
    s, dw, alpha = spd(rng, 4), rng.normal(size=4), rng.normal(size=4)
    ref = transfer_coefficient(dw, alpha, s)
    assert transfer_coefficient(3 * dw, 0.01 * alpha, 25 * s) == pytest.approx(ref)
    assert np.isnan(transfer_coefficient(np.zeros(4), alpha, s))


def test_monthly_tc_demeans_the_forecast() -> None:
    """Only relative forecasts matter: a common shift of mu leaves every TC unchanged."""
    rng = np.random.default_rng(3)
    sig = np.stack([spd(rng, 4) for _ in range(3)])
    w, b, mu = rng.dirichlet(np.ones(4), 3), np.full((3, 4), 0.25), rng.normal(size=(3, 4))
    w[1] = np.nan  # a month with nothing invested
    tc = monthly_tc(w, mu, sig, b)
    assert np.isnan(tc[1]) and not np.isnan(tc[[0, 2]]).any()
    np.testing.assert_allclose(monthly_tc(w, mu + 0.7, sig, b), tc)


def test_cap_weights_from_the_log_panel() -> None:
    panel = pd.DataFrame({"month": ["2012-01", "2012-01", "2012-02", "2012-02"],
                          "industry": ["A", "B", "A", "B"],
                          "size": np.log([10.0, 5.0, 1.0, 1.0]),
                          "nfirms": np.log([1.0, 6.0, 3.0, 1.0])})  # fmt: skip
    w = cap_weights(panel, [pd.Period("2012-02", "M"), pd.Period("2012-01", "M")], ["B", "A"])
    np.testing.assert_allclose(w, [[0.25, 0.75], [0.75, 0.25]])  # rows follow the origins
    with pytest.raises(ValueError, match="missing"):
        cap_weights(panel, [pd.Period("2012-03", "M")], ["A", "B"])


def test_minvar_weights_on_a_diagonal_covariance() -> None:
    s = np.diag([1.0, 2.0, 4.0])[None]
    np.testing.assert_allclose(minvar_weights(s)[0], np.array([4, 2, 1]) / 7, atol=1e-8)


def test_recorder_reads_weights_and_cash_at_the_plan_day() -> None:
    path = flat_then(3, 1, 2.0, assets=("A", "B"))  # A and B double at the start of month 1
    nocost = Costs(fee=0.0, plan_fee=0.0, half_spread=0.0)

    def decide(k: int, acct: Account, p: MarketPath) -> Decision:
        return Decision(buys={"A": 300.0, "B": 100.0}) if k == 0 else Decision()

    rec = WeightRecorder(["A", "B"])
    run_path(path, decide, 500.0, 0.0, nocost, load_scale(), record=rec)
    np.testing.assert_allclose(rec.weights, [[0.75, 0.25]] * 3)
    np.testing.assert_allclose(rec.cash_share, [0.2, 100 / 900, 100 / 900])
