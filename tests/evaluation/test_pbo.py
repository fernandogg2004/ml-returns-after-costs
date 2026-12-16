"""CSCV / PBO (docs/math/data_snooping.md §2, §3): structure, a hand case, Proposition 2's
null value and the skill case."""

from __future__ import annotations

import math

import numpy as np
import pytest

from project.evaluation.pbo import growth, pbo, splits


def test_split_count_and_balance() -> None:
    m = splits(16)
    assert m.shape == (math.comb(16, 8), 16) == (12870, 16)
    assert (m.sum(axis=1) == 8).all()
    assert len({tuple(r) for r in m}) == 12870  # all distinct
    with pytest.raises(ValueError):
        splits(5)


def test_growth_hand_case() -> None:
    """x = (0.01, 0.03): mean 0.02, variance 0.0001; gamma 5: g = 0.02 - 2 * 0.0001 = 0.0198."""
    assert growth(np.array([[0.01], [0.03]]), 5.0)[0] == pytest.approx(0.0198)


def test_block_aggregation_matches_direct_scores() -> None:
    """The fast block-sum score equals g computed directly on the chosen months (one split)."""
    rng = np.random.default_rng(1)
    x = 0.01 * rng.standard_normal((143, 4))
    r = pbo(x, 5.0, 4)  # C(4, 2) = 6 splits
    blocks = np.array_split(np.arange(143), 4)
    first = np.concatenate([blocks[0], blocks[1]])  # split 0 = blocks (0, 1) in-sample
    rest = np.concatenate([blocks[2], blocks[3]])
    n_star = int(np.argmax(growth(x[first], 5.0)))
    assert r.g_is[0] == pytest.approx(growth(x[first], 5.0)[n_star])
    assert r.g_oos[0] == pytest.approx(growth(x[rest], 5.0)[n_star])


def test_lambda_map() -> None:
    """With N = 2: OOS rank 1 gives omega = 1/3 and lambda = log(1/2) < 0; rank 2 the opposite."""
    x = np.zeros((32, 2))
    x[:16, 0], x[16:, 1] = 0.02, 0.02  # config 0 good early, config 1 good late
    r = pbo(x, 1.0, 2)  # gamma 1: g = mean; split 0 = first half in-sample
    assert r.lam[0] == pytest.approx(math.log(0.5))
    assert r.pbo == 1.0  # the IS winner is always the OOS loser


@pytest.mark.parametrize("n", [6, 12])
def test_null_pbo_is_one_half(n: int) -> None:
    """Proposition 2: exchangeable i.i.d. columns, even N -> PBO = 1/2 (mean over 200 draws)."""
    rng = np.random.default_rng(20261214 + n)
    vals = [pbo(0.01 * rng.standard_normal((143, n))).pbo for _ in range(200)]
    assert abs(float(np.mean(vals)) - 0.5) < 0.05


def test_skill_drives_pbo_towards_zero() -> None:
    rng = np.random.default_rng(3)
    out = []
    for t in (143, 600):
        x = 0.01 * rng.standard_normal((t, 6))
        x[:, 0] += 0.003  # +0.3 sigma per month
        out.append(np.mean([pbo(x + 0.01 * rng.standard_normal((t, 6))).pbo for _ in range(20)]))
    assert out[1] < out[0] < 0.5
