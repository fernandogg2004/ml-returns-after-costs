"""PSR, DSR, Lo's factor and the trial count (docs/math/diagnostics.md §6, tests of §8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.evaluation.sharpe import (
    count_trials,
    dsr,
    expected_max_sr,
    lo_annual_sr,
    lo_eta,
    psr,
    sharpe_stats,
)


def test_bailey_lopez_de_prado_2014_worked_example() -> None:
    """Annual SR 2.5 over 5 years of daily returns (T = 1250), skew -3, kurtosis 10, N = 100
    trials with annual SR variance 0.5: the paper reports SR0 = 0.1132 and DSR = 0.9004."""
    sr, v = 2.5 / np.sqrt(250), 0.5 / 250
    assert expected_max_sr(100, v) == pytest.approx(0.1132, abs=5e-4)
    assert dsr(sr, 1250, -3.0, 10.0, 100, v) == pytest.approx(0.9004, abs=1e-3)


def test_psr_is_one_half_at_the_benchmark_and_dsr_never_exceeds_psr() -> None:
    assert psr(0.2, 0.2, 141, -0.5, 6.0) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    for _ in range(200):
        sr, g3, g4 = rng.uniform(-0.3, 0.5), rng.uniform(-2, 1), rng.uniform(3, 12)
        n, v = int(rng.integers(2, 500)), rng.uniform(1e-4, 0.05)
        assert dsr(sr, 141, g3, g4, n, v) <= psr(sr, 0.0, 141, g3, g4) + 1e-15


def test_expected_max_matches_simulation_and_grows_with_n() -> None:
    """The SR0 approximation against the mean maximum of N i.i.d. N(0, V) draws."""
    rng = np.random.default_rng(1)
    v = 0.01
    for n in (10, 100, 1000):
        sim = rng.normal(0, np.sqrt(v), (4000, n)).max(axis=1).mean()
        assert expected_max_sr(n, v) == pytest.approx(sim, rel=0.03)
    assert expected_max_sr(1, v) == 0.0
    assert expected_max_sr(50, v) < expected_max_sr(51, v)


def test_sharpe_stats_on_a_normal_sample() -> None:
    d = np.random.default_rng(2).normal(0.01, 0.04, 200_000)
    s = sharpe_stats(d)
    assert s["sr"] == pytest.approx(0.25, abs=0.01) and s["t"] == 200_000
    assert s["skew"] == pytest.approx(0.0, abs=0.02) and s["kurt"] == pytest.approx(3.0, abs=0.05)
    with pytest.raises(ValueError, match="non-constant"):
        sharpe_stats(np.ones(10))


def test_lo_factor() -> None:
    assert lo_eta(np.zeros(11)) == pytest.approx(np.sqrt(12))
    rho = 0.3 ** np.arange(1, 12)  # AR(1), phi = 0.3: positive autocorrelation shrinks the SR
    assert lo_eta(rho) < np.sqrt(12)
    assert np.isnan(lo_eta(np.full(11, -0.5)))
    d = np.random.default_rng(3).normal(0.01, 0.04, 120)
    assert np.isfinite(lo_annual_sr(d))


def test_count_trials_rule() -> None:
    log = pd.DataFrame({
        "phase": [6, 6, 6, 6, 6, 6, 6, 3],
        "purpose": ["calibration", "calibration", "reported", "reported", "reported",
                    "secondary", "reported", "reported"],
        "policy": ['P3({"delta": 0.1})', 'P3({"delta": 0.25})', "P0", "P3", "P3", "P3-P0",
                   "P1", "P1"],
        "scenario": ["calib", "calib", "R0", "R0", "R0", "R0", "f0", "x"],
    })  # fmt: skip
    # two P3 calibration settings + P3 in R0 (logged twice) + P1 in f0; P0, the comparison
    # row and the Phase 3 row do not count
    assert count_trials(log) == 4
