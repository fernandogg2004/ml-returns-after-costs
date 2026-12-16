"""Tests for ES forecasts and backtests (tail_risk.md Part A; V1, V2, V4, V7)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy import integrate, stats

from project.risk.es_backtest import (
    es_backtest,
    es_normal,
    es_t,
    fz0_loss,
    simulate_returns,
    var_t_level,
    z_stats,
)

ALPHA = 0.025


def _es_by_integration(ppf: Callable[[float], float], alpha: float) -> float:
    """ES = (1/a) int_0^a VaR_u du with VaR_u = -ppf(u) (Lemma A1)."""
    val, _ = integrate.quad(lambda u: -ppf(u), 0.0, alpha, limit=200, epsabs=1e-13, epsrel=1e-12)
    return float(val) / alpha


def test_v1_es_normal_matches_integration() -> None:
    h = 0.0025
    num = _es_by_integration(lambda u: np.sqrt(h) * stats.norm.ppf(u), ALPHA)
    assert es_normal(np.array([h]), ALPHA)[0] == pytest.approx(num, rel=1e-8)


@pytest.mark.parametrize("nu", [3.0, 5.0, 8.0, 30.0])
def test_v1_es_t_matches_integration(nu: float) -> None:
    h, s = 0.0025, np.sqrt((nu - 2) / nu)
    num = _es_by_integration(lambda u: np.sqrt(h) * s * stats.t.ppf(u, nu), ALPHA)
    assert es_t(np.array([h]), ALPHA, nu)[0] == pytest.approx(num, rel=1e-8)
    # VaR: the quantile itself
    assert var_t_level(np.array([h]), ALPHA, nu)[0] == pytest.approx(
        -np.sqrt(h) * s * stats.t.ppf(ALPHA, nu), rel=1e-12
    )


def test_es_t_tends_to_normal() -> None:
    h = np.array([0.004])
    assert es_t(h, ALPHA, 1e6)[0] == pytest.approx(es_normal(h, ALPHA)[0], rel=1e-4)


def test_v7_hand_case() -> None:
    x = np.array([-0.10, 0.02, -0.03, 0.01, -0.20])
    var = np.full(5, 0.05)
    es = np.array([0.08, 0.08, 0.08, 0.08, 0.10])
    z1, z2, n = z_stats(x, var, es, 0.2)
    # hits: t=0 (-0.10/0.08 = -1.25) and t=4 (-0.20/0.10 = -2.0)
    assert n == 2
    assert z1 == pytest.approx((-1.25 - 2.0) / 2 + 1, abs=1e-12)
    assert z2 == pytest.approx((-1.25 - 2.0) / (5 * 0.2) + 1, abs=1e-12)
    z1b, _, nb = z_stats(np.full(5, 0.01), var, es, 0.2)
    assert nb == 0 and np.isnan(z1b)


@pytest.mark.parametrize("nu", [None, 5.0])
def test_v2_mean_z2_is_zero_under_the_model(nu: float | None) -> None:
    rng = np.random.default_rng(1)
    h = rng.uniform(0.001, 0.006, 284)
    if nu is None:
        var, es = stats.norm.ppf(1 - ALPHA) * np.sqrt(h), es_normal(h, ALPHA)
    else:
        var, es = var_t_level(h, ALPHA, nu), es_t(h, ALPHA, nu)
    _, z2, _ = z_stats(simulate_returns(h, nu, 40_000, rng), var, es, ALPHA)
    assert abs(z2.mean()) < 3 * z2.std() / np.sqrt(len(z2))


def test_backtest_flags_underestimated_risk_and_not_the_truth() -> None:
    rng = np.random.default_rng(2)
    h = np.full(2000, 0.003)
    x = np.sqrt(1.5 * h) * rng.standard_normal(2000)  # true variance 1.5 h
    bad = es_backtest(x, h, ALPHA, None, draws=4000, seed=3)
    good = es_backtest(x, 1.5 * h, ALPHA, None, draws=4000, seed=3)
    assert bad.p_z2 < 0.01 and bad.z2 < 0
    assert good.p_z2 > 0.01


def test_z1_sees_variance_matched_fat_tails() -> None:
    """Unit-variance t3 forecast as normal: fewer but larger exceedances at 97.5%.

    Z2 can stay near 0 here (the two effects offset), Z1 does not; V3 reports this power gap.
    """
    rng = np.random.default_rng(5)
    h = np.full(2000, 0.003)
    x = np.sqrt(h) * rng.standard_t(3, 2000) / np.sqrt(3.0)
    bad = es_backtest(x, h, ALPHA, None, draws=4000, seed=3)
    assert bad.p_z1 < 0.01


def test_v4_fz0_is_minimized_at_the_true_pair() -> None:
    rng = np.random.default_rng(4)
    nu = 5.0
    x = rng.standard_t(nu, 400_000) * np.sqrt((nu - 2) / nu)
    v0 = -var_t_level(np.array([1.0]), ALPHA, nu)[0]
    e0 = -es_t(np.array([1.0]), ALPHA, nu)[0]
    best = fz0_loss(np.full_like(x, v0), np.full_like(x, e0), x, ALPHA).mean()
    for dv, de in [(0.15, 0.0), (-0.15, 0.0), (0.0, 0.2), (0.0, -0.2), (0.1, 0.1), (-0.1, -0.1)]:
        v, e = v0 + dv, min(e0 + de, v0 + dv - 1e-6)
        other = fz0_loss(np.full_like(x, v), np.full_like(x, e), x, ALPHA).mean()
        assert other > best


def test_fz0_scale_shift() -> None:
    """Rescaling x, v, e by c adds ln c to the loss (A3 dimensional check)."""
    x, v, e = np.array([-0.08, 0.01]), np.array([-0.05, -0.05]), np.array([-0.07, -0.07])
    c = 3.7
    np.testing.assert_allclose(
        fz0_loss(c * v, c * e, c * x, ALPHA), fz0_loss(v, e, x, ALPHA) + np.log(c), rtol=1e-12
    )
    with pytest.raises(ValueError):
        fz0_loss(v, np.zeros(2), x, ALPHA)
