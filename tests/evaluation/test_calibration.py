"""Paired CE-difference s.e. and the calibration selection rule (evaluation.md §6.1)."""

from __future__ import annotations

import numpy as np
import pytest

from project.evaluation.calibration import p3_key, p4_key, select
from project.evaluation.utility import (
    ce_diff_standard_error,
    ce_standard_error,
    certainty_equivalent,
)


@pytest.mark.parametrize("gamma", [1.0, 5.0])
def test_constant_partner_reduces_to_single_se(gamma: float) -> None:
    w = np.exp(np.random.default_rng(0).normal(np.log(2e4), 0.3, 500))
    assert ce_diff_standard_error(w, np.full(500, 7.0), gamma) == pytest.approx(
        ce_standard_error(w, gamma), rel=1e-10
    )


def test_paired_se_matches_replication_spread() -> None:
    """Correlated lognormal pairs: mean of the formula vs the sd of CE_a - CE_b over 2000 reps."""
    rng, gamma, m = np.random.default_rng(1), 5.0, 500
    diffs, ses = [], []
    for _ in range(2000):
        common = rng.normal(0, 0.25, m)
        wa = np.exp(np.log(2e4) + common + rng.normal(0, 0.05, m))
        wb = np.exp(np.log(2e4) + 0.95 * common + rng.normal(0, 0.05, m))
        diffs.append(certainty_equivalent(wa, gamma) - certainty_equivalent(wb, gamma))
        ses.append(ce_diff_standard_error(wa, wb, gamma))
    # sd over 2000 reps has relative s.e. ~1.6%; first-order delta error at M=500 is small
    assert np.mean(ses) == pytest.approx(np.std(diffs, ddof=1), rel=0.08)
    # pairing matters: the unpaired hypot would be several times larger
    assert np.mean(ses) < 0.5 * np.hypot(ce_standard_error(wa, gamma), ce_standard_error(wb, gamma))


def test_paired_se_edge_cases() -> None:
    w = np.array([1.0, 2.0, 3.0])
    assert ce_diff_standard_error(w, w, 5.0) == 0.0
    assert np.isnan(ce_diff_standard_error(w, np.array([1.0, 0.0, 3.0]), 5.0))  # Lemma 1
    with pytest.raises(ValueError):
        ce_diff_standard_error(w, w[:2], 5.0)


def test_select_ties_go_to_less_trading() -> None:
    rng = np.random.default_rng(2)
    base = np.exp(np.log(2e4) + rng.normal(0, 0.2, 500))
    near = base * np.exp(rng.normal(0, 0.01, 500))  # differs from base by path noise only
    cfgs = [{"delta": d} for d in (0.01, 0.05, 0.10, 0.25)]
    # 0.05 identical to 0.01 (gap 0), 0.10 within noise (a statistical tie), 0.25 clearly worse
    sel = select(np.stack([base, base, near, base * 0.9]), 5.0, cfgs, p3_key)
    assert sel.ties == (0, 1, 2) and sel.chosen == 2
    assert sel.gap[2] < 2 * sel.gap_se[2] and sel.gap[3] > 2 * sel.gap_se[3]


def test_select_clear_winner_and_p4_order() -> None:
    rng = np.random.default_rng(3)
    base = np.exp(np.log(2e4) + rng.normal(0, 0.2, 500))
    sel = select(np.stack([base, base * 1.2]), 5.0, [{"delta": 0.25}, {"delta": 0.005}], p3_key)
    assert sel.ties == (1,) and sel.chosen == 1  # a clear winner beats "less trading"
    cfgs = [{"K": k, "p_min": p, "no_rebuy": nr} for k in (49, 5) for p in (0.0, 100.0)
            for nr in (False, True)]  # fmt: skip
    assert min(cfgs, key=p4_key) == {"K": 5, "p_min": 100.0, "no_rebuy": True}
    with pytest.raises(ValueError):
        select(np.stack([base]), 5.0, cfgs, p4_key)
