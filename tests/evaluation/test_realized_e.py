"""6(h4e) realized-path script: settings, summaries, the DSR inputs (diagnostics.md §0, §6)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import realized_e as re_  # type: ignore[import-not-found]

SEL = yaml.safe_load(Path("config/experiments/phase6_selected.yaml").read_text("utf-8"))


def test_settings_use_the_frozen_policies_and_the_whole_block() -> None:
    st = re_.settings(SEL, 141, ["f0", "g2"])
    assert set(st) == {"R0", "f0", "g2"} and all(s.horizon == 141 for s in st.values())
    assert st["R0"].params["P3"] == {"delta": SEL["P3"]["delta"]}
    p4 = st["R0"].params["P4"]["params"]
    assert (p4.K, p4.p_min, p4.no_rebuy) == (SEL["P4"]["K"], SEL["P4"]["p_min"], True)
    assert st["f0"].costs.fee == 0.0 and st["g2"].gamma == 2.0
    assert not re_.SKIP & {"f0", "g2"} and {"h24", "h60", "h240"} <= re_.SKIP
    cfg = yaml.safe_load(re_.CONFIG.read_text("utf-8"))
    assert len([s for s in cfg["scenarios"] if s not in re_.SKIP]) == 18  # as in the logged run


def fake(rng: np.random.Generator, sids: list[str], c0s: list[float]) -> list[dict[str, Any]]:
    rows = []
    for sid in sids:
        pols = re_.POLICIES if sid == "R0" else re_.POLICIES[:4]
        for p in pols:
            for c in c0s:
                rows.append({"sid": sid, "policy": p, "c0": c,
                             "r": rng.normal(0.005, 0.03, 141).tolist()})  # fmt: skip
    return rows


def test_sharpe_block_v_dsr_and_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    c0s = [100.0, 1000.0]
    monkeypatch.setattr(re_, "C0S", c0s)
    rows = fake(np.random.default_rng(0), ["R0", "f0", "g2"], c0s)
    out = re_.sharpe_block(rows, n_trials=91, n_all=275)
    r = {(x["sid"], x["policy"], x["c0"]): np.array(x["r"]) for x in rows}
    act = [("R0", p) for p in re_.ACTIVE] + [
        (s, p) for s in ("f0", "g2") for p in ("P1", "P2", "P3")
    ]
    srs = [np.mean(d) / np.std(d, ddof=1)
           for d in (r[(s, p, 1000.0)] - r[(s, "P0", 1000.0)] for s, p in act)]  # fmt: skip
    assert out["v"][1000.0] == pytest.approx(np.var(srs, ddof=1))  # V over 4 + 6 configurations
    for p in re_.ACTIVE:
        for x in out["by_policy"][p]:
            assert x["dsr"] <= x["psr"] and x["dsr_n_all"] <= x["dsr"]
            assert x["ir"] == pytest.approx(np.sqrt(12) * x["sr"])
    assert [x["c0"] for x in out["by_policy"]["P1"]] == c0s


def test_primary_orders_by_c0_and_keeps_every_policy() -> None:
    rows = [{"sid": "R0", "policy": p, "c0": c, "metrics": {"twr": c}, "costs": {},
             "windows": {}, "tc": None, "cash_share": 0.0, "violation": False}
            for p in re_.POLICIES for c in (1000.0, 50.0)]  # fmt: skip
    rows.append({**rows[0], "sid": "f0"})  # other scenarios are not part of the primary table
    out = re_.primary(rows)
    assert list(out) == re_.POLICIES and out["P2"]["c0"] == [50.0, 1000.0]


def test_plain_makes_numpy_values_yaml_safe() -> None:
    x = {1.5: [np.float64(2.0), np.int64(3), np.bool_(True)], "k": (np.float32(1.0),)}
    dumped = yaml.safe_dump(re_._plain(x))
    assert yaml.safe_load(dumped) == {"1.5": [2.0, 3.0, True], "k": [1.0]}
