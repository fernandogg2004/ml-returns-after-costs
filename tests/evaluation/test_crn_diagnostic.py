"""6(h3d) CRN diagnostic (secondary_runs.md §8, Proposition 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import crn_diagnostic as cd  # type: ignore[import-not-found]


def test_proportional_wealth_gives_the_exact_ratio() -> None:
    """W_P = k W_A on every path: CE and the delta-method terms scale by k, so
    v_CRN = (1 - k)^2 v and v_ind = (1 + k^2) v, rho = (1 + k^2) / (1 - k)^2 = 5 at k = 1/2."""
    wa = np.exp(np.random.default_rng(0).normal(9, 0.4, 2000))
    vc, vi = cd.delta_method(wa, 0.5 * wa)
    assert vi / vc == pytest.approx(5.0, rel=1e-9)
    e = cd.empirical(wa, 0.5 * wa, np.random.default_rng(1))
    assert e["rho"] == pytest.approx(5.0, rel=1e-9) and e["paths_per_set"] == 100


def test_independent_paths_give_no_reduction() -> None:
    rng = np.random.default_rng(2)
    wa, wp = np.exp(rng.normal(9, 0.4, 20000)), np.exp(rng.normal(9, 0.4, 20000))
    vc, vi = cd.delta_method(wa, wp)
    assert vi / vc == pytest.approx(1.0, abs=0.03)
    e = cd.empirical(wa, wp, np.random.default_rng(3))
    assert e["lo"] < 1.0 < e["hi"]


def test_diagnose_shapes_and_band_ratio() -> None:
    """Strongly correlated policies: rho > 1, so dropping CRN widens the band (ratio > 1)."""
    rng = np.random.default_rng(4)
    n_c0 = len(cd.C0S)

    def job(m: int) -> np.ndarray:
        base = np.exp(rng.normal(9, 0.3, (1, n_c0, m)))
        return base * np.exp(rng.normal(0, 0.02, (4, n_c0, m)))  # policies share paths

    w = [job(400)] + [job(60) * np.exp(rng.normal(0, 0.05)) for _ in range(30)]
    res = cd.diagnose(w)
    assert set(res) == set(cd.COMPARISONS)
    for r in res.values():
        assert len(r["rho_point"]) == n_c0 and min(r["rho_point"]) > 5
        assert all(b > 1 for b in r["band_ratio"])
        assert all(len(q) == 3 and q[0] <= q[1] <= q[2] for q in r["rho_reps_q25_q50_q75"])
