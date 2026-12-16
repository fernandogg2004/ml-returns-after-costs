"""6(h3f) P4 runner (secondary_runs.md §6): per-path units reproduce harness.run; the gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from project.evaluation.harness import Setting, run
from project.evaluation.load import ter_map
from project.policies.miqp import P4Params
from project.simulator.tax import load_scale
from tests.evaluation.test_harness import store

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import p4_e  # type: ignore[import-not-found]

SCALE = load_scale()


def test_units_reproduce_harness_run_path_by_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same seed layout and inner loop: unit (k, j) is path j of job k of harness.run."""
    s = store()
    pols, c0s = ["P0", "P2", "P4"], [100.0, 2500.0]
    st = Setting(horizon=4, params={"P4": {"params": P4Params(K=2, time_limit=30.0)}})
    monkeypatch.setattr(p4_e, "POLICIES", pols)
    monkeypatch.setattr(p4_e, "C0S", c0s)
    ref = run(s, pols, c0s, st, ter_map(s.industries), SCALE, 2.0, seed=5, b=1, m=2, m0=3)
    p4_e._init(s, st)
    us = p4_e.units(5, 1, 2, 3, len(s.months), 2.0, st.horizon)
    assert [(k, j) for k, j, _ in us] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for k, j, idx in us:
        r = p4_e.job((k, j, idx))
        w = ref["point_wealth"][..., j] if k == 0 else ref["rep_wealth"][k - 1, ..., j]
        np.testing.assert_array_equal(np.reshape(r["w"], (len(pols), len(c0s))), w)
        assert len(r["p4"]) == len(c0s) and all(len(a["status"]) == 4 for a in r["p4"])
        assert r["bad"] == [0] * len(pols) * len(c0s)


def test_resume_skips_units_already_logged(tmp_path: Path) -> None:
    s = store()
    log = tmp_path / "units.jsonl"
    log.write_text(json.dumps({"k": 0, "j": 0, "w": [1.0]}) + "\n")
    p4_e.run_units(s, Setting(horizon=4), [(0, 0, [0, 1, 2, 3])], log, workers=1)
    assert log.read_text().count("\n") == 1  # nothing re-run, nothing appended


def fake_rows(b: int, m: int, m0: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    np_, nc = len(p4_e.POLICIES), len(p4_e.C0S)
    audit = {"status": ["optimal", "timelimit"], "found": [True, True], "gap": [0.0, 1e-3],
             "obj": [1.0, 2.0], "fallbacks": 0}  # fmt: skip
    return [{"k": k, "j": j, "w": np.exp(rng.normal(10, 0.2, np_ * nc)).tolist(),
             "bad": [0] * (np_ * nc), "p4": [audit] * nc}
            for k in range(b + 1) for j in range(m if k else m0)]  # fmt: skip


def test_assemble_follows_the_job_loop_order_and_refuses_missing_paths() -> None:
    rows = fake_rows(2, 3, 4, np.random.default_rng(0))
    w, bad = p4_e.assemble(rows[::-1], 2, 3, 4)  # any order in the file
    assert [x.shape for x in w] == [(4, 3, 4), (4, 3, 3), (4, 3, 3)]
    r = rows[5]  # child 1, path 1: flat index p * 3 + c
    assert (r["k"], r["j"]) == (1, 1) and w[1][3, 2, 1] == r["w"][3 * 3 + 2]
    assert bad[0].shape == (4, 3) and bad[0].sum() == 0
    with pytest.raises(ValueError, match="missing"):
        p4_e.assemble(rows[1:], 2, 3, 4)


def test_summary_band_is_delta_plus_minus_1_96_sigma() -> None:
    rows = fake_rows(5, 4, 6, np.random.default_rng(1))
    s = p4_e.summarize(*p4_e.assemble(rows, 5, 4, 6), rows)
    for c in s["comparisons"].values():
        d, sd, lo, hi = (np.array(c[k]) for k in ("delta", "sigma", "lower", "upper"))
        np.testing.assert_allclose(hi - d, 1.96 * sd)
        np.testing.assert_allclose(d - lo, 1.96 * sd)
    assert set(s["comparisons"]) == {"P4-P0", "P4-P1", "P4-P2"}
    q = s["quality"][0]
    assert q["solves"] == 2 * len(rows) and q["time_limited_share"] == 0.5


def test_gate_halves_the_budget_only_above_72_hours() -> None:
    at = 72 * 3600 * 12 / (20 * 20 + 100)  # mean wall s per unit that projects to exactly 72 h
    g = p4_e.gate([at, at], workers=12)
    assert g["projected_hours"]["full"] == pytest.approx(72.0) and g["branch"] == "full"
    assert g["projected_hours"]["half"] == pytest.approx(72.0 * 150 / 500)
    g = p4_e.gate([at * 1.01], workers=12)
    assert g["branch"] == "half" and g["budget"] == (10, 10, 50)
