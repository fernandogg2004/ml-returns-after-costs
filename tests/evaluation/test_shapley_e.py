"""6(h4f) Shapley script: subsets, gaps, efficiency and bands (diagnostics.md §5.2)."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import shapley_e as sh  # type: ignore[import-not-found]
from secondary_e import CONFIG, scenario  # type: ignore[import-not-found]

CFG = yaml.safe_load(CONFIG.read_text("utf-8"))
SEL = yaml.safe_load(Path("config/experiments/phase6_selected.yaml").read_text("utf-8"))


def test_the_eight_scenarios_are_the_eight_subsets_with_frictions_switched_off() -> None:
    subsets = {frozenset(c) for r in range(4) for c in combinations(sh.PLAYERS, r)}
    assert {frozenset(v) for v in sh.ON.values()} == subsets and len(sh.ON) == 8
    for sid, on in sh.ON.items():
        st, _, bud = scenario(CFG, sid, SEL)
        assert (st.costs.fee > 0) == ("fee" in on) and st.tax_on == ("tax" in on)
        assert (st.costs.half_spread > 0) == ("spread" in on)
        assert (st.p0_half_spread or 0.0) > 0 or "spread" not in on
        assert bud == CFG["budget"] and st.horizon == 120 and st.gamma == 5.0


def test_gaps_follow_the_comparison_indices() -> None:
    ce = np.arange(4 * 3, dtype=float).reshape(4, 3) ** 2
    reps = np.stack([ce, 2 * ce])
    g = sh.gaps(ce, reps)
    np.testing.assert_array_equal(g["P3-P1"][0], ce[3] - ce[1])
    np.testing.assert_array_equal(g["P2-P0"][1], reps[:, 2] - reps[:, 0])


def test_decompose_is_efficient_and_additive_v_gives_one_at_a_time() -> None:
    rng = np.random.default_rng(3)
    base, eff = rng.normal(size=(2, 1, 4)), {p: rng.normal(size=(2, 30, 4)) for p in sh.PLAYERS}
    v: dict[frozenset[str], tuple[np.ndarray, np.ndarray]] = {}
    for r in range(4):
        for c in combinations(sh.PLAYERS, r):
            s = frozenset(c)
            pt = base[0, 0] + sum((eff[p][0, 0] for p in s), np.zeros(4))
            rep = base[1] + sum((eff[p][1] for p in s), np.zeros((30, 4)))
            v[s] = (pt, rep)
    out = sh.decompose(v)
    assert out["efficiency_resid"] < 1e-12
    for p in sh.PLAYERS:  # additive v: phi_i = v({i}) - v(empty)
        np.testing.assert_allclose(out[p]["est"], eff[p][0, 0])
        assert all(
            lo <= e <= hi
            for lo, e, hi in zip(out[p]["lower"], out[p]["est"], out[p]["upper"], strict=True)
        )
    np.testing.assert_allclose(out["none"]["est"], base[0, 0])


def test_decompose_refuses_a_missing_subset() -> None:
    v: dict[frozenset[str], tuple[np.ndarray, np.ndarray]] = {
        frozenset(): (np.zeros(2), np.zeros((3, 2)))
    }
    with pytest.raises(ValueError, match="every subset"):
        sh.decompose(v)
