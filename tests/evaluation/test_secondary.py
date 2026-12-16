"""6(h3) secondary run script (secondary_runs.md §1-§3): scenario mapping and summaries."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from project.evaluation.harness import Setting
from project.evaluation.load import scenario_costs

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import secondary_e as se  # type: ignore[import-not-found]

CFG = yaml.safe_load(se.CONFIG.read_text("utf-8"))
SEL = {"P3": {"delta": 0.25}}


def test_every_scenario_changes_exactly_its_own_fields() -> None:
    base, g0, b0 = se.scenario(CFG, "R0", SEL)
    costs, s_p0 = scenario_costs("S1")
    assert base == Setting(costs=costs, p0_half_spread=s_p0, params={"P3": {"delta": 0.25}})
    assert g0 == 5.0 and b0 == {"b": 100, "m": 100, "m0": 1000}
    want = {"g2": {"gamma": 2.0}, "g10": {"gamma": 10.0}, "a50": {"a": 50.0},
            "a250": {"a": 250.0}, "h60": {"horizon": 60}, "h240": {"horizon": 240},
            "h24": {"horizon": 24}, "taxoff": {"tax_on": False}, "day16": {"plan_dom": 16},
            "o1b": {"readings": ("b", "a", "a")}, "o2b": {"readings": ("a", "b", "a")},
            "o3b": {"readings": ("a", "a", "b")}, "tmoff": {"two_month": False},
            "voi": {"model": "M0"}, "kelly": {"gamma": 1.0}}  # fmt: skip
    for sid in CFG["scenarios"]:
        st, gamma, _ = se.scenario(CFG, sid, SEL)
        diff = {k: v for k, v in vars(st).items() if v != vars(base)[k]}
        if sid in want:
            assert diff == want[sid], sid
        elif sid in ("ft0", "st0", "off0"):  # Shapley subsets (diagnostics.md §5.2): tax and costs
            assert set(diff) <= {"costs", "p0_half_spread", "tax_on"} and not st.tax_on, sid
        elif sid != "R0":
            assert set(diff) <= {"costs", "p0_half_spread"} and diff, sid  # cost scenarios
        assert gamma == (float(CFG["scenarios"][sid].get("gamma", 5.0)))  # Kelly: CE at 5
    assert se.scenario(CFG, "f2", SEL)[0].costs.fee == 2.0
    assert se.scenario(CFG, "fplan1", SEL)[0].costs.plan_fee == 1.0
    s0 = se.scenario(CFG, "s0", SEL)[0]
    assert s0.costs.half_spread == 0.0 and s0.p0_half_spread == 0.0
    assert se.scenario(CFG, "h24", SEL)[2]["m0"] == 500


def test_a_fee_off_the_registered_grid_is_refused() -> None:
    cfg = {**CFG, "scenarios": {"x": {"fee": 3.0}}}
    with pytest.raises(ValueError, match="robustness grid"):
        se.scenario(cfg, "x", SEL)


def test_summary_bands_and_paid_amount() -> None:
    rng = np.random.default_rng(0)
    w = [np.exp(rng.normal(9, 0.3, (4, len(se.C0S), 50))) for _ in range(31)]
    st = Setting(horizon=24, a=50.0)
    s = se.summarize(w, st, 5.0, sup_t=True)
    for c in s["comparisons"].values():
        d, lo, hi = (np.array(c[k]) for k in ("delta", "lower", "upper"))
        assert (lo <= d).all() and (d <= hi).all()
        np.testing.assert_allclose(np.array(c["delta_over_paid"]) * (np.array(se.C0S) + 1200), d)
        assert c["sup_t"]["crit"] >= max(c["pointwise_crit_95"])  # sup-t is wider
    assert s["ce_reps"].shape == (30, 4, len(se.C0S))


def test_projection_scales_with_budget_and_horizon() -> None:
    days = se.projected_days(CFG, tbar=1.0)
    assert days["h240"] == pytest.approx(2 * days["R0"])
    assert days["h24"] == pytest.approx(days["R0"] * 0.2 * 10_500 / 11_000)


def test_dirty_ignores_only_the_runner_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def fake(*a: str) -> str:
        calls.append(a)
        return ""

    monkeypatch.setattr(se, "_git", fake)
    assert se.dirty() == ""
    assert calls == [("status", "--porcelain", "--", ".", *se.RUN_OUTPUTS)]
    assert set(se.RUN_OUTPUTS) == {":(exclude)experiments/log.csv",
                                   ":(exclude)experiments/phase6/secondary"}  # fmt: skip
