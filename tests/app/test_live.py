"""Live-record page (live_record.md §7 l6): loader reshaping and the page in its two states."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1", "::1"])]

APP = Path(__file__).parents[2] / "app"
sys.path.insert(0, str(APP))
import live  # type: ignore[import-not-found]  # noqa: E402

POLICIES = ["P0", "P1", "P2", "P3", "P4"]


def decide(origin: str) -> dict[str, object]:
    intended = {
        live.key(p, c0, g): {
            "eur": {"Drugs": 0.6 * c0, "_MKT": 0.3 * c0},
            "cash": 0.1 * c0,
            "units": {},
        }
        for p in POLICIES
        for c0 in live.C0S
        for g in live.GAMMAS
    }
    return {"kind": "decide", "origin": origin, "late": False, "intended": intended}


def folder(tmp: Path, settled: bool) -> Path:
    rec = [decide("2026-10")]
    if settled:
        rec += [{"kind": "settle", "month": "2026-11"}, decide("2026-11")]
        rows = [{"account": live.key(p, 500.0, 5.0), "policy": p, "c0": 500.0, "gamma": 5.0,
                 "month": m, "value": v, "flow": f, "twr": 0.01, "prospective": True}
                for p in POLICIES for m, v, f in (("2026-11", 610.0, 600.0),)]  # fmt: skip
        pd.DataFrame(rows).to_csv(tmp / "scores_monthly.csv", index=False)
        summ = [{"account": live.key(p, 500.0, 5.0), "policy": p, "c0": 500.0, "gamma": 5.0,
                 "through": "2026-11", "months": 1, "liquidation_value": 605.0,
                 "paid_in": 600.0, "fees": 2.0, "spread": 0.3, "taxes": 0.0, "orders": 3}
                for p in POLICIES]  # fmt: skip
        pd.DataFrame(summ).to_csv(tmp / "scores_summary.csv", index=False)
        ic = {"month": "2026-11", "prospective": True, "ic_M5_lgbm": 0.1, "ic_M3_ridge": 0.05}
        pd.DataFrame([ic]).to_csv(tmp / "scores_ic.csv", index=False)
    (tmp / "record.jsonl").write_text("\n".join(json.dumps(e) for e in rec) + "\n", "utf-8")
    return tmp


def test_holdings_shares_add_to_one_per_policy(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("LIVE_DIR", str(folder(tmp_path, settled=False)))
    lv = live.load()
    assert len(lv.decides) == 1 and lv.settled == [] and lv.monthly.empty
    h = live.holdings(lv.decides[-1], 500.0, 5.0)
    assert set(h.policy) == set(POLICIES)
    assert h.groupby("policy").share.sum().round(12).eq(1.0).all()
    assert set(h.asset) == {"Drugs", "Whole market", "Cash"}


def test_paths_add_the_money_paid_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_DIR", str(folder(tmp_path, settled=True)))
    d = live.paths(live.load(), 500.0, 5.0)
    assert len(d) == 5 and (d.paid == 600.0).all()


@pytest.mark.parametrize("settled", [False, True])
def test_page_renders_both_states_and_recommends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settled: bool
) -> None:
    monkeypatch.setenv("LIVE_DIR", str(folder(tmp_path, settled)))
    at = AppTest.from_file(str(APP / "views/live.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    text = "\n".join(str(m.value) for m in [*at.markdown, *at.caption, *at.info])
    assert "recommend" not in text.lower()
    assert ("No month has been settled yet" in text) is not settled


def test_page_without_a_record_says_how_to_fetch_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_DIR", str(tmp_path))  # empty folder
    at = AppTest.from_file(str(APP / "views/live.py"), default_timeout=60)
    at.run()
    assert not at.exception and "git fetch origin live-record" in at.info[0].value
