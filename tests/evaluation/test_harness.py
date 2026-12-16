"""Harness tests (evaluation.md §4, §9.6): index paths, common random numbers, determinism."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bundles import BundleStore, make_store
from project.evaluation.harness import Setting, index_paths, run
from project.simulator.tax import load_scale
from tests.evaluation.test_bundles import synthetic

SCALE = load_scale()


def store() -> BundleStore:
    months = pd.period_range("2012-01", "2012-08", freq="M")
    return make_store(months, *synthetic(months))


def test_index_paths_shape_range_and_seed() -> None:
    p1 = index_paths(np.random.default_rng(1), 141, 4.0, 5, 120, outer=True)
    p2 = index_paths(np.random.default_rng(1), 141, 4.0, 5, 120, outer=False)
    assert p1.shape == p2.shape == (5, 120) and p1.min() >= 0 and p1.max() < 141
    assert np.array_equal(p1, index_paths(np.random.default_rng(1), 141, 4.0, 5, 120, True))
    steps = np.diff(p2, axis=1) % 141  # inner paths on the actual block: mostly consecutive months
    assert (steps == 1).mean() > 0.6  # mean block 4 -> a new block with probability 1/4


def test_crn_p3_without_band_equals_p2_on_every_path() -> None:
    s = store()
    st = Setting(horizon=6, params={"P3": {"delta": math.inf}})
    ter = {c: 0.0015 for c in s.daily.columns}
    out = run(s, ["P2", "P3"], [100.0, 1000.0], st, ter, SCALE, 2.0, seed=7, b=1, m=3, m0=3)
    np.testing.assert_array_equal(out["point_wealth"][0], out["point_wealth"][1])
    assert out["rep_wealth"].shape == (1, 2, 2, 3)


def test_same_seed_same_results_with_one_or_two_workers() -> None:
    s = store()
    st = Setting(horizon=5, params={"P3": {"delta": 0.05}})
    ter = {c: 0.0015 for c in s.daily.columns}
    args = (s, ["P0", "P2", "P3"], [100.0, 2500.0], st, ter, SCALE, 2.0)
    one = run(*args, seed=11, b=2, m=2, m0=3, workers=1)
    two = run(*args, seed=11, b=2, m=2, m0=3, workers=2)
    for k in one:
        np.testing.assert_array_equal(one[k], two[k])
    other = run(*args, seed=12, b=2, m=2, m0=3, workers=1)
    assert not np.array_equal(one["rep_wealth"], other["rep_wealth"])
    assert (one["point_wealth"] > 0).all() and one["point_violations"].sum() == 0
    with pytest.raises(ValueError, match="unknown policy"):
        run(s, ["P9"], [100.0], st, ter, SCALE, 2.0, seed=1, b=0, m=1, m0=1)


def test_tax_switches_reach_run_path_and_defaults_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """secondary_runs.md §7a: Setting.readings / two_month are passed to every run_path call."""
    from project.evaluation import harness

    s = store()
    ter = {c: 0.0015 for c in s.daily.columns}
    args = (s, ["P0", "P2"], [100.0], Setting(horizon=5), ter, SCALE, 2.0)
    base = run(*args, seed=3, b=1, m=2, m0=2)
    seen: list[tuple[object, object]] = []
    from project.simulator.run import run_path as real

    def spy(*a: object, **k: object) -> object:
        seen.append((k["readings"], k["two_month"]))
        return real(*a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(harness, "run_path", spy)
    again = run(*args, seed=3, b=1, m=2, m0=2)
    for k in base:
        np.testing.assert_array_equal(base[k], again[k])
    assert set(seen) == {(("a", "a", "a"), True)}
    seen.clear()
    st = Setting(horizon=5, readings=("b", "a", "a"), two_month=False)
    run(s, ["P0"], [100.0], st, ter, SCALE, 2.0, seed=3, b=0, m=1, m0=1)
    assert set(seen) == {(("b", "a", "a"), False)}


def test_index_paths_unchanged_for_h_le_t_and_valid_for_h_gt_t() -> None:
    """secondary_runs.md §7b. The hashes were recorded with the code before the change."""
    import hashlib

    want = {False: "d284c8d853ce6d06", True: "3e19899abd61d699"}
    for outer, digest in want.items():
        p = index_paths(np.random.default_rng(20261127), 141, 2.0, 7, 120, outer)
        assert hashlib.sha256(p.tobytes()).hexdigest()[:16] == digest
    short = index_paths(np.random.default_rng(5), 141, 2.0, 50, 24, outer=False)
    long_ = index_paths(np.random.default_rng(5), 141, 2.0, 50, 120, outer=False)
    np.testing.assert_array_equal(short, long_[:, :24])  # Lemma 3: prefixes
    p = index_paths(np.random.default_rng(9), 141, 2.0, 400, 240, outer=False)
    assert p.shape == (400, 240) and p.min() >= 0 and p.max() < 141
    steps = np.diff(p, axis=1) % 141 == 1
    # a block continues unless a new one starts (prob 1/2), and a fresh start lands on the
    # successor with prob 1/141: P(step = +1) = 1/2 + 1/2 x 1/141
    assert abs(steps.mean() - (0.5 + 0.5 / 141)) < 0.01
