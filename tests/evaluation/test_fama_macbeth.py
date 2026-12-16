"""Tests for Fama-MacBeth: exact recovery, rank deficiency, and simulation validation
(factor_research.md §6.3; derivations D2-D3). Seeds fixed; Monte Carlo sizes chosen so the
suite stays fast while tolerances remain several MC standard errors wide."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from project.evaluation.fama_macbeth import fama_macbeth, monthly_slopes

N, T = 49, 284


def make_panel(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """x: (T, N, K) characteristics; y: (T, N) next-month targets."""
    t, n, k = x.shape
    months = pd.period_range("2000-01", periods=t, freq="M")
    idx = pd.MultiIndex.from_product([months, range(n)], names=["month", "industry"])
    cols = {f"x{j}": x[:, :, j].ravel() for j in range(k)}
    return pd.DataFrame({**cols, "y": y.ravel()}, index=idx)


def test_exact_recovery_without_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (24, N, 2))
    y = 0.01 + 0.02 * x[:, :, 0] - 0.005 * x[:, :, 1]
    res = fama_macbeth(make_panel(x, y), ["x0", "x1"], "y")
    np.testing.assert_allclose(res.summary["mean"], [0.01, 0.02, -0.005], atol=1e-12)
    assert res.rank_deficient == [] and res.condition.max() < 10


def test_rank_deficient_month_is_reported_not_dropped_silently() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (3, N, 2))
    x[1, :, 1] = 2 * x[1, :, 0]  # collinear in month 2
    gammas, cond, deficient = monthly_slopes(
        make_panel(x, rng.normal(size=(3, N))), ["x0", "x1"], "y"
    )
    assert deficient == [pd.Period("2000-02", "M")]
    assert gammas.iloc[1].isna().all() and cond.iloc[1] > 1e10  # month 2000-02


def simulate(
    rng: np.random.Generator, gamma: float, rho: float = 0.3
) -> tuple[pd.DataFrame, np.ndarray]:
    """y_{i,t+1} = gamma_t z_i + z_i f_{t+1} + e: common shock loading on z (derivations D3)."""
    z = np.linspace(-1, 1, N)
    eta = np.zeros(T)
    for t in range(1, T):
        eta[t] = rho * eta[t - 1] + rng.normal(0, 0.002)
    f = rng.normal(0, 0.01, T)
    y = (gamma + eta + f)[:, None] * z[None, :] + rng.normal(0, 0.03, (T, N))
    x = np.broadcast_to(z, (T, N))[:, :, None].copy()
    return make_panel(x, y), z


def pooled_iid_se(panel: pd.DataFrame) -> float:
    x = panel["x0"].to_numpy()
    y = panel["y"].to_numpy()
    z = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(z, y, rcond=None)
    resid = y - z @ coef
    s2 = resid @ resid / (len(y) - 2)
    return math.sqrt(s2 / float(((x - x.mean()) ** 2).sum()))


def test_simulation_recovery_coverage_size_and_pooled_se_failure() -> None:
    rng = np.random.default_rng(2026)
    reps, gamma = 250, 0.002
    cover = reject_null = pooled_reject = 0
    estimates = []
    for _ in range(reps):
        panel, _ = simulate(rng, gamma)
        s = fama_macbeth(panel, ["x0"], "y")
        estimates.append(s.stat("x0", "mean"))
        cover += int(abs(s.stat("x0", "mean") - gamma) <= 1.96 * s.stat("x0", "se"))
        null_panel, _ = simulate(rng, 0.0)
        s0 = fama_macbeth(null_panel, ["x0"], "y")
        reject_null += int(s0.stat("x0", "p") < 0.05)
        pooled_reject += int(abs(s0.stat("x0", "mean")) > 1.96 * pooled_iid_se(null_panel))
    mc = 3 * math.sqrt(0.05 * 0.95 / reps)
    assert np.mean(estimates) == pytest.approx(gamma, abs=4 * np.std(estimates) / math.sqrt(reps))
    assert abs(cover / reps - 0.95) < mc + 0.02  # NW coverage (slight finite-T undercoverage)
    assert abs(reject_null / reps - 0.05) < mc + 0.02  # FM size
    # Pooled iid SEs: D3 predicts the rejection rate for this design (z uniform, mean z² = m,
    # persistent slope noise eta): R = Var_true / Var_naive, rate = P(|Z| > 1.96 / sqrt(R)).
    z = np.linspace(-1, 1, N)
    m = float((z**2).mean())
    var_true = (0.01**2 + 0.002**2 / 0.7**2 + 0.03**2 / (N * m)) / T
    var_naive = (m * 0.01**2 + m * 0.002**2 / (1 - 0.09) + 0.03**2) / (T * N * m)
    expected = math.erfc(1.96 / math.sqrt(var_true / var_naive) / math.sqrt(2))  # ≈ 0.252
    sd = math.sqrt(expected * (1 - expected) / reps)
    assert abs(pooled_reject / reps - expected) < 3 * sd
    assert pooled_reject / reps > 3 * 0.05  # i.e. several times the nominal size
