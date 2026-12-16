"""Tests for project.evaluation.inference (factor_research.md §6.1, §6.2, §6.4; derivations D4)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from project.evaluation.inference import (
    fixed_b_critical_value,
    flat_months,
    hac_mean_test,
    holm,
    ic_series,
    newey_west_lrv,
    nw_lag,
    tost,
)


def test_nw_lag_rule() -> None:
    assert nw_lag(284) == 5 and nw_lag(100) == 4


def test_ic_hand_case_with_ties() -> None:
    idx = pd.MultiIndex.from_product(
        [[pd.Period("2000-01", "M")], list("abcde")], names=["month", "i"]
    )
    df = pd.DataFrame(
        {"z": [1.0, 2.0, 2.0, 4.0, 5.0], "y": [0.1, 0.3, 0.2, 0.5, np.nan]}, index=idx
    )
    # Rows with both present: a,b,c,d. Ranks z: [1, 2.5, 2.5, 4]; ranks y: [1, 3, 2, 4].
    rz, ry = np.array([1, 2.5, 2.5, 4.0]), np.array([1, 3, 2, 4.0])
    expected = np.corrcoef(rz, ry)[0, 1]
    assert ic_series(df, "z", "y").iloc[0] == pytest.approx(expected)


def test_newey_west_hand_case() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])  # u = [-1.5, -0.5, 0.5, 1.5]
    g0 = (2.25 + 0.25 + 0.25 + 2.25) / 4  # 1.25
    g1 = (-0.5 * -1.5 + 0.5 * -0.5 + 1.5 * 0.5) / 4  # 0.3125
    assert newey_west_lrv(x, 1) == pytest.approx(g0 + 2 * 0.5 * g1)
    with pytest.raises(ValueError, match="NaN"):
        newey_west_lrv(np.array([1.0, np.nan]), 1)


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6])
def test_newey_west_matches_bartlett_expectation_on_ar1(rho: float) -> None:
    """Average NW (L=5, T=284) ≈ the Bartlett expectation of D4 (−0%, −11%, −30% vs omega)."""
    rng = np.random.default_rng(42)
    t, lag, reps = 284, 5, 600
    target = sum(
        (1 - abs(h) / (lag + 1)) * rho ** abs(h) / (1 - rho**2) for h in range(-lag, lag + 1)
    )
    est = []
    for _ in range(reps):
        e = rng.standard_normal(t + 200)
        x = np.zeros_like(e)
        for k in range(1, len(e)):
            x[k] = rho * x[k - 1] + e[k]
        est.append(newey_west_lrv(x[200:], lag))
    # The O(1/T) bias of gamma_hat(h) is not in the target; 8% covers it plus MC error.
    assert np.mean(est) == pytest.approx(target, rel=0.08)


def test_hac_t_test_size_under_null() -> None:
    rng = np.random.default_rng(7)
    reps, t = 2000, 284
    rejections = sum(hac_mean_test(rng.standard_normal(t))[3] < 0.05 for _ in range(reps))
    rate = rejections / reps
    tolerance = 3 * math.sqrt(0.05 * 0.95 / reps) + 0.01  # MC error + small size distortion
    assert abs(rate - 0.05) < tolerance


def test_fixed_b_critical_values_behave() -> None:
    small = fixed_b_critical_value(0.001, n_sim=4000, t_sim=500)
    ours = fixed_b_critical_value(6 / 284, n_sim=4000, t_sim=500)
    big = fixed_b_critical_value(0.2, n_sim=4000, t_sim=500)
    assert small == pytest.approx(1.96, abs=0.08)  # b → 0 recovers the normal limit
    assert small < big and ours < big
    # Sanity anchor (not a source of truth): Kiefer-Vogelsang Bartlett polynomial, from memory.
    kv = 1.96 + 2.9694 * 0.2 + 0.4160 * 0.04 - 0.5324 * 0.008
    assert big == pytest.approx(kv, abs=0.12)


def test_benjamini_yekutieli_hand_case() -> None:
    from project.evaluation.inference import benjamini_yekutieli

    # m = 3, c = 1 + 1/2 + 1/3 = 11/6. Ascending p: .01 (r1), .02 (r2), .5 (r3).
    # raw: .01*3c/1 = .055, .02*3c/2 = .055, .5*3c/3 = .9167 → step-up minima keep them.
    c = 11 / 6
    assert benjamini_yekutieli([0.5, 0.01, 0.02]) == pytest.approx(
        [min(1.0, 0.5 * c), 0.01 * 3 * c, 0.02 * 3 * c / 2]
    )


def test_holm_hand_case() -> None:
    # sorted p: .005,.01,.03,.04 → ×4,×3,×2,×1 = .02,.03,.06,.04 → running max .02,.03,.06,.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_tost_hand_case_and_interval_duality() -> None:
    x = np.array([0.01, -0.01, 0.01, -0.01])  # mean 0; lag 0 -> se = 0.01 / 2
    r = tost(x, eps=0.0157, lag=0)
    z = 0.0157 / 0.005
    assert r["mean"] == 0 and r["se"] == pytest.approx(0.005)
    assert r["p"] == pytest.approx(0.5 * math.erfc(z / math.sqrt(2)))
    inside = r["lo90"] > -0.0157 and r["hi90"] < 0.0157
    assert inside == (r["p"] < 0.05)
    with pytest.raises(ValueError):
        tost(x, eps=0.0)
    assert tost(x, eps=0.0157, lag=0, fixed_b=True)["equivalent_fixed_b"] == 1.0
    assert tost(x, eps=0.001, lag=0, fixed_b=True)["equivalent_fixed_b"] == 0.0


def ar1(rng: np.random.Generator, n: int, t: int, phi: float) -> np.ndarray:
    e = rng.standard_normal((n, t + 50))
    x = np.zeros_like(e)
    for k in range(1, t + 50):
        x[:, k] = phi * x[:, k - 1] + e[:, k]
    return x[:, 50:] * math.sqrt(1 - phi**2)  # unit variance


def test_tost_size_at_the_margin_and_power_inside() -> None:
    """H3 V6: AR(1) loss differences, T = 284 as on O. At the boundary E[x] = eps the rejection
    rate is <= 5% (up to Monte Carlo error and HAC small-sample bias); at E[x] = 0 with
    se << eps it rejects almost always."""
    rng, t, eps, sd = np.random.default_rng(7), 284, 0.0157, 0.05
    z = ar1(rng, 2000, t, 0.3)
    at_margin = np.mean([tost(eps + sd * row, eps)["p"] < 0.05 for row in z])
    inside = np.mean([tost(0.01 * sd * row, eps)["p"] < 0.05 for row in z[:200]])
    assert at_margin < 0.05 + 3 * math.sqrt(0.05 * 0.95 / 2000) + 0.01
    assert inside > 0.99


def test_flat_months_sees_through_rounding() -> None:
    """A constant month with differences of one rounding error is constant (D-014)."""
    idx = pd.MultiIndex.from_product([["a", "b", "c"], range(4)], names=["month", "industry"])
    c = 1e-3
    tiny = np.nextafter(c, 1.0)
    f = pd.Series([c, c, c, c, c, tiny, c, tiny, 1e-3, 2e-3, 3e-3, 4e-3], index=idx)
    assert (f.groupby(level="month").std() == 0).tolist() == [True, False, False]  # the old test
    assert flat_months(f).tolist() == [True, True, False]
