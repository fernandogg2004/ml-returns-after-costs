"""Ledoit-Wolf tests (risk_models.md §6.3; derivations D-LW)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.risk.covariance import gmv_weights, ledoit_wolf, rolling_ledoit_wolf


def reference_lw(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Direct, loop-based transcription of LW 2004 (independent of the vectorized code)."""
    n, p = int(x.shape[0]), int(x.shape[1])
    xc = x - x.mean(axis=0)
    s = sum(np.outer(r, r) for r in xc) / n

    def norm2(a: np.ndarray) -> float:
        return float(np.trace(a @ a.T)) / p

    m = np.trace(s) / p
    d2 = norm2(s - m * np.eye(p))
    b2 = min(sum(norm2(np.outer(r, r) - s) for r in xc) / n**2, d2)
    return b2 / d2 * m * np.eye(p) + (1 - b2 / d2) * s, b2 / d2


def sim(n: int, p: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ev = np.linspace(0.5, 3.0, p) ** 2 * 1e-3
    q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    sigma = q @ np.diag(ev) @ q.T
    return rng.multivariate_normal(np.zeros(p), sigma, size=n), sigma


def test_matches_independent_transcription() -> None:
    x, _ = sim(60, 12, seed=0)
    ref, ref_delta = reference_lw(x)
    got = ledoit_wolf(x)
    np.testing.assert_allclose(got.sigma, ref, rtol=1e-10, atol=1e-15)
    assert got.delta == pytest.approx(ref_delta, rel=1e-10)


@pytest.mark.parametrize("n", [60, 245])  # p/n = 0.82 and 0.2 with p = 49
def test_lower_frobenius_loss_than_sample(n: int) -> None:
    loss_s, loss_lw = [], []
    for k in range(60):
        x, sigma = sim(n, 49, seed=k)
        xc = x - x.mean(0)
        loss_s.append(np.sum((xc.T @ xc / n - sigma) ** 2))
        loss_lw.append(np.sum((ledoit_wolf(x).sigma - sigma) ** 2))
    assert np.mean(loss_lw) < np.mean(loss_s)


def test_intensity_vanishes_with_sample_size_and_pd_when_p_exceeds_n() -> None:
    d_small = ledoit_wolf(sim(60, 10, seed=1)[0]).delta
    d_large = ledoit_wolf(sim(20_000, 10, seed=1)[0]).delta
    assert d_large < d_small and d_large < 0.02
    wide = ledoit_wolf(sim(30, 49, seed=2)[0])  # p > n: sample covariance is singular
    assert wide.eig_min > 0 and np.isfinite(wide.condition)


def test_gmv_weights_and_conditioning_report() -> None:
    sigma = np.diag([1.0, 4.0])
    w = gmv_weights(sigma)
    np.testing.assert_allclose(w, [0.8, 0.2])  # inverse-variance for a diagonal matrix
    eq = np.array([0.5, 0.5])
    assert w @ sigma @ w < eq @ sigma @ eq
    est = ledoit_wolf(sim(60, 5, seed=3)[0])
    eig = np.linalg.eigvalsh(est.sigma)
    assert est.condition == pytest.approx(eig[-1] / eig[0])


def test_rolling_window_is_point_in_time_and_drops_incomplete_assets() -> None:
    rng = np.random.default_rng(4)
    idx = pd.period_range("2000-01", periods=70, freq="M")
    r = pd.DataFrame(rng.normal(0, 0.05, (70, 3)), index=idx, columns=["A", "B", "C"])
    r.iloc[65, 2] = np.nan  # C missing in month 66
    out = rolling_ledoit_wolf(r, window=60)
    assert min(out) == pd.Period("2004-12", "M")  # first month with 60 observations
    assets, est = out[pd.Period("2004-12", "M")]
    assert assets == ["A", "B", "C"]
    np.testing.assert_allclose(est.sigma, ledoit_wolf(r.iloc[:60].to_numpy()).sigma)
    assert out[pd.Period("2005-10", "M")][0] == ["A", "B"]  # C excluded while its gap is in window
