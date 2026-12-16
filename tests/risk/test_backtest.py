"""VaR backtest tests (risk_models.md §6.5; derivations D-V)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from project.risk.backtest import christoffersen, kupiec, var_normal, var_t


def test_var_quantiles() -> None:
    assert var_normal(np.array([0.04]), 0.01)[0] == pytest.approx(2.326348 * 0.2, rel=1e-6)
    z = stats.t.rvs(5.0, size=400_000, random_state=0) * math.sqrt(3 / 5)  # unit-variance t_5
    v = var_t(np.array([1.0]), 0.01, 5.0)[0]
    assert np.mean(z < -v) == pytest.approx(0.01, abs=0.001)


def test_kupiec_hand_case_and_exact_pvalue() -> None:
    hits = np.zeros(100, dtype=int)
    hits[[10, 50, 90]] = 1
    out = kupiec(hits, 0.01)
    lr = -2 * (97 * math.log(0.99) + 3 * math.log(0.01) - 97 * math.log(0.97) - 3 * math.log(0.03))
    assert out["lr_uc"] == pytest.approx(lr)
    # brute force: probability of an LR at least as large under Binomial(100, 0.01)
    brute = 0.0
    for k in range(101):
        pk = k / 100
        lr_k = -2 * (
            (100 - k) * math.log(0.99) + (k * math.log(0.01) if k else 0)
            - ((100 - k) * math.log(1 - pk) if k < 100 else 0) - (k * math.log(pk) if k else 0)
        )  # fmt: skip
        if lr_k >= lr - 1e-12:
            brute += stats.binom.pmf(k, 100, 0.01)
    assert out["p_exact"] == pytest.approx(brute)


def test_exact_kupiec_size_is_controlled_while_asymptotic_is_not() -> None:
    t, p = 284, 0.01
    pmf = stats.binom.pmf(np.arange(t + 1), t, p)
    size_exact = sum(pmf[k] for k in range(t + 1) if kupiec(_hits(k, t), p)["p_exact"] <= 0.05)
    size_asym = sum(pmf[k] for k in range(t + 1) if kupiec(_hits(k, t), p)["p_asym"] <= 0.05)
    assert size_exact <= 0.05
    assert size_asym == pytest.approx(0.0837, abs=0.002)  # derivations: 8.4%


def _hits(k: int, t: int) -> np.ndarray:
    h = np.zeros(t, dtype=int)
    h[:k] = 1
    return h


def test_christoffersen_hand_case_and_undefined() -> None:
    h = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    out = christoffersen(h, 0.1)
    assert (out["n00"], out["n01"], out["n10"], out["n11"]) == (4, 2, 2, 1)
    pi01, pi11, pi = 2 / 6, 1 / 3, 3 / 9
    ll_r = 6 * math.log(1 - pi) + 3 * math.log(pi)
    ll_m = 4 * math.log(1 - pi01) + 2 * math.log(pi01) + 2 * math.log(1 - pi11) + math.log(pi11)
    assert out["lr_ind"] == pytest.approx(-2 * (ll_r - ll_m))
    none = christoffersen(np.zeros(50, dtype=int), 0.01)
    assert math.isnan(none["lr_ind"]) and math.isnan(none["p_cc"])  # pi11 not estimable


def test_christoffersen_size_and_power() -> None:
    rng = np.random.default_rng(0)
    t, p, reps = 284, 0.05, 1000
    iid = [christoffersen((rng.random(t) < p).astype(int), p)["p_ind"] for _ in range(reps)]
    size = np.mean([q < 0.05 for q in iid if not math.isnan(q)])
    clustered = []
    for _ in range(reps):  # Markov hits: P(hit | hit) = 0.4, P(hit | no hit) = 0.03
        h = np.zeros(t, dtype=int)
        for k in range(1, t):
            h[k] = int(rng.random() < (0.4 if h[k - 1] else 0.03))
        clustered.append(christoffersen(h, p)["p_ind"])
    power = np.mean([q < 0.05 for q in clustered if not math.isnan(q)])
    assert size < 0.10  # reported, not assumed: small-sample size of the chi2 approximation
    assert power > 0.8
