"""Live scoring (live_record.md §2-§3, §7 l3): prospective flag, IC, account tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bundles import MARKET
from project.live import record as R
from project.live import score as S
from project.simulator.tax import load_scale
from tests.live.test_record import INDS, ST, TER, daily, decides


def record(n: int, late: int | None = None) -> list[dict[str, Any]]:
    """n decisions (origins 2026-10 ..) and the n settlements that follow each of them."""
    out: list[dict[str, Any]] = []
    for k, d in enumerate(decides(n)):
        mu = d["mu"]["M5_lgbm"]
        d |= {"kind": "decide", "late": k == late, "last_complete": d["origin"],
              "committed_utc": f"2026-12-{10 + 2 * k:02d}T00:00:00+00:00",
              "mu": {"M5_lgbm": mu, "M3_ridge": [-x for x in mu]}}  # fmt: skip
        m = pd.Period(d["origin"], "M") + 1
        blk = daily([m], seed=k)
        s = {"kind": "settle", "month": str(m), "label": list(mu),  # label = M5 forecast
             "committed_utc": f"2026-12-{11 + 2 * k:02d}T00:00:00+00:00",
             "daily_eur": {"dates": [str(x.date()) for x in blk.index],
                           "assets": [*INDS, MARKET], "data": blk.to_numpy().tolist()}}  # fmt: skip
        out += [d, s]
    return out


def test_prospective_needs_not_late_and_an_earlier_commit() -> None:
    d = {"late": False, "last_complete": "2026-10", "origin": "2026-10",
         "committed_utc": "2026-12-01T00:00:00+00:00"}  # fmt: skip
    s = {"committed_utc": "2026-12-02T00:00:00+00:00"}
    assert S.prospective(d, s)
    assert not S.prospective(d | {"late": True}, s)
    assert not S.prospective(d | {"last_complete": "2026-11"}, s)
    assert not S.prospective(d, {"committed_utc": "2026-11-30T00:00:00+00:00"})


def test_ic_and_prospective_flags() -> None:
    ic = S.ic_table(record(3, late=1))
    assert np.allclose(ic["ic_M5_lgbm"], 1.0) and np.allclose(ic["ic_M3_ridge"], -1.0)
    assert ic["prospective"].tolist() == [True, False, True]


def test_settled_month_without_its_decision_is_refused() -> None:
    rec = record(2)
    with pytest.raises(ValueError, match="without a decision"):
        S.pairs([rec[1]])


def test_account_tables_are_consistent() -> None:
    accts = [R.LiveAccount(p, 500.0, 5.0) for p in ("P0", "P2", "P3")]
    monthly, summary = S.accounts(record(3), accts, lambda g: ST, TER, load_scale())
    assert len(monthly) == 9 and len(summary) == 3
    for _, row in summary.iterrows():
        mine = monthly[monthly["account"] == row["account"]]
        assert row["paid_in"] == pytest.approx(500.0 + 3 * 100.0)
        assert mine["flow"].sum() == pytest.approx(row["paid_in"])
        grown = float(np.prod(1 + mine["twr"]))  # TWR chain is consistent with the values
        assert grown > 0 and row["liquidation_value"] <= mine["value"].iloc[-1] + 1e-9
