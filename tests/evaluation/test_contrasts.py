"""6(h3) between-scenario contrasts (secondary_runs.md §4-5)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import contrasts_e as ct  # type: ignore[import-not-found]

from project.evaluation.utility import certainty_equivalent


def wealth(seed: int, jobs: int = 21) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [np.exp(rng.normal(9, 0.3, (4, len(ct.C0S), 40))) for _ in range(jobs)]


def test_contrast_of_a_scenario_with_itself_is_zero() -> None:
    w = wealth(0)
    for v in ct.contrast(w, w).values():
        assert np.allclose(v["delta"], 0) and np.allclose(v["sigma"], 0)
        assert np.allclose(v["mc_se"], 0)


def test_doubling_wealth_on_every_path_adds_one_ce() -> None:
    """CE is homogeneous of degree 1 (evaluation.md §3): CE(2W) - CE(W) = CE(W)."""
    w = wealth(1)
    out = ct.contrast([2 * x for x in w], w)
    p = ct.POLICIES.index("P2")
    want = [certainty_equivalent(w[0][p, c], ct.GAMMA) for c in range(len(ct.C0S))]
    np.testing.assert_allclose(out["P2"]["delta"], want, rtol=1e-12)
    assert set(out) == {"P1", "P2", "P3"}


def test_different_paths_or_jobs_are_refused() -> None:
    with pytest.raises(ValueError, match="same jobs"):
        ct.contrast(wealth(0), wealth(0, jobs=5))
