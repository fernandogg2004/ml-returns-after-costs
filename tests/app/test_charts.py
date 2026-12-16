"""Dashboard chart builders: each spec validates against Vega-Lite,
carries a tooltip, uses the fixed colours, and never splits a panel's y-axis."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[2] / "app"))
import charts as ch  # type: ignore[import-not-found]
import results as rs  # type: ignore[import-not-found]


def spec(chart: Any) -> str:
    out: str = json.dumps(chart.to_dict())  # to_dict() validates against the Vega-Lite schema
    return out


def test_bands_chart_three_panels_with_tooltips_and_marker() -> None:
    s = spec(ch.bands_chart(rs.bands(), 1000.0))
    assert json.loads(s)["hconcat"].__len__() == 3
    assert '"tooltip"' in s and ch.ACCENT in s and '"type": "log"' in s
    assert '"independent"' not in s  # one y-scale per panel, no dual axis


def test_lines_chart_colours_follow_the_entity() -> None:
    d = rs.ce()
    s = spec(ch.lines_chart(d, "policy", "ce_pct", "CE, % of paid", ch.POLICY, 1000.0))
    for p in ("P0", "P1", "P2", "P3"):
        assert ch.POLICY[p] in s
    assert ch.POLICY["P4"] not in s  # absent series get no colour slot
    assert '"mark": {"type": "text"' in s or '"type": "text"' in s  # direct labels (<= 4)


def test_lines_chart_with_band_and_many_series_has_no_direct_labels() -> None:
    d = rs.shapley("P3-P1")
    s = spec(ch.lines_chart(d, "part", "delta_pct", "% of paid", ch.PART, 1000.0,
                            band=("lower_pct", "upper_pct")))  # fmt: skip
    assert '"type": "area"' in s and '"type": "text"' not in s  # 5 series: legend only


def test_forest_chart_clamps_and_keeps_scenario_order() -> None:
    s = json.loads(spec(ch.forest_chart(rs.scenarios(1000.0), "P3-P1")))
    assert any(layer.get("encoding", {}).get("x", {}).get("scale", {}).get("clamp")
               for layer in s["layer"])  # fmt: skip
    assert s["layer"][0]["encoding"]["y"]["sort"][0] == "R0"


def test_holdout_chart_one_capital() -> None:
    d = json.loads(spec(ch.holdout_chart(rs.holdout(), 1000.0)))
    rows = [r for v in d["datasets"].values() for r in v if "wealth" in r]
    assert {r["policy"] for r in rows} == {"P0", "P1", "P2", "P3", "P4"}
    assert {r["c0"] for r in rows} == {1000.0}
    assert round(next(r["wealth"] for r in rows if r["policy"] == "P0")) == 6035  # holdout note


def test_worth_chart_bars_and_paid_line() -> None:
    c = rs.ce()
    d = c[c.c0 == 1000.0].assign(name=lambda x: x.policy.map(rs.NAMES))
    s = json.loads(spec(ch.worth_chart(d, 13000.0)))
    assert [layer["mark"]["type"] for layer in s["layer"]] == ["bar", "rule", "text"]
    rows = [r for v in s["datasets"].values() for r in v]
    assert {"paid": 13000.0} in rows
    assert round(next(r["ce"] for r in rows if r.get("policy") == "P0")) == 24081


def test_parts_chart_colours_by_direction() -> None:
    sh = rs.shapley("P3-P1")
    d = sh[(sh.c0 == 1000.0) & (sh.part != "total")].assign(label=lambda x: x.part)
    s = spec(ch.parts_chart(d))
    assert "narrows the gap" in s and "widens the gap" in s
    assert ch.POLICY["P1"] in s and ch.POLICY["P3"] in s
