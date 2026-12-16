"""Live record (live_record.md §2-§3, §7 l2): hash chain, replay causality, preview."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from project.evaluation.bundles import MARKET
from project.evaluation.harness import Setting
from project.live import record as R
from project.simulator.engine import Costs
from project.simulator.tax import load_scale

INDS = ["Agric", "Food", "Soda"]
TER = {**dict.fromkeys(INDS, 0.004), MARKET: 0.0007}
ST = Setting(costs=Costs(1.0, 0.0, 0.001), p0_half_spread=0.0002,
             params={"P3": {"delta": 0.25}})  # fmt: skip


def decides(n: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        w = rng.dirichlet(np.ones(len(INDS)))
        a = 0.05 * rng.standard_normal((len(INDS), len(INDS)))
        out.append({"origin": str(pd.Period("2026-10", "M") + k), "industries": INDS,
                    "w_star": {g: w.tolist() for g in ("2", "5", "10")},
                    "sigma": (a @ a.T + 0.002 * np.eye(len(INDS))).tolist(),
                    "mu": {"M5_lgbm": (0.01 * rng.standard_normal(3)).tolist()}})  # fmt: skip
    return out


def daily(months: list[pd.Period], seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(np.concatenate([pd.bdate_range(m.start_time, m.end_time.normalize())
                                            for m in months]))  # fmt: skip
    return pd.DataFrame(0.01 * rng.standard_normal((len(days), len(INDS) + 1)), days,
                        [*INDS, MARKET])  # fmt: skip


def test_chain_detects_an_edited_line(tmp_path: Path) -> None:
    f = tmp_path / "record.jsonl"
    for k in range(3):
        R.append(f, {"kind": "decide", "k": k})
    assert R.verify_chain(f) == []
    lines = f.read_text("utf-8").splitlines()
    edited = json.loads(lines[1]) | {"k": 99}
    lines[1] = json.dumps(edited, sort_keys=True, separators=(",", ":"))
    f.write_text("\n".join(lines) + "\n", "utf-8")
    assert R.verify_chain(f) == ["line 3: prev does not match line 2"]
    with pytest.raises(ValueError):
        R.append(f, {"kind": "decide", "k": 3})


@pytest.mark.parametrize("policy", ["P0", "P1", "P2", "P3"])
def test_replay_is_causal(policy: str) -> None:
    """Holdings after month k are the same whether or not month k + 1 is in the replay:
    nothing a decision uses comes from a later month (the replay side of Proposition 1)."""
    d = decides(4)
    months = [pd.Period(x["origin"], "M") + 1 for x in d]
    df, scale = daily(months), load_scale()
    acct = R.LiveAccount(policy, 500.0, 5.0)
    short = R.replay(acct, d[:3], df, ST, TER, scale)
    long = R.replay(acct, d, df, ST, TER, scale)
    cut = short.path.dates[int(short.path.last_day[-1])]  # short's terminal liquidation is here

    def trades(r: R.Replay) -> dict[str, list[tuple[pd.Timestamp, str, float]]]:
        assert r.result.account is not None
        return {
            a: [(t.date, t.side, t.units) for t in v if t.date < cut]
            for a, v in r.result.account.log.items()
        }

    assert trades(short) == trades(long)
    assert short.result.monthly_wealth == long.result.monthly_wealth[:3]


def test_preview_executes_at_end_of_month_prices() -> None:
    """With the placeholder month, intended holdings are bought at the last settled close."""
    d = decides(3)
    months = [pd.Period(x["origin"], "M") + 1 for x in d]
    df = pd.concat([daily(months[:2]), R.placeholder(months[2], [*INDS, MARKET])])
    rep = R.replay(R.LiveAccount("P1", 1000.0, 5.0), d, df, ST, TER, load_scale())
    p = rep.path
    last = int(p.last_day[1])
    for a in INDS:  # placeholder prices only carry the TER drag
        ratio = p.price(int(p.last_day[2]), a) / p.price(last, a)
        assert 0.999 < ratio < 1.0
    assert rep.holdings and rep.cash >= -1e-9


def test_replay_refuses_a_gap_in_origins() -> None:
    d = decides(3)
    with pytest.raises(ValueError, match="consecutive"):
        R.replay(R.LiveAccount("P0", 50.0, 5.0), [d[0], d[2]], daily([pd.Period("2026-11", "M")]),
                 ST, TER, load_scale())  # fmt: skip


def with_orders(d: list[dict[str, Any]], key: str, rep: R.Replay) -> list[dict[str, Any]]:
    return [x | {"orders": {key: R.to_json(o)}} for x, o in zip(d, rep.decisions, strict=True)]


@pytest.mark.parametrize("policy", ["P0", "P2", "P3"])
def test_p0_p3_orders_are_recomputed_and_checked(policy: str) -> None:
    d = decides(3)
    df, scale = daily([pd.Period(x["origin"], "M") + 1 for x in d]), load_scale()
    acct = R.LiveAccount(policy, 500.0, 5.0)
    first = R.replay(acct, d, df, ST, TER, scale)
    again = R.replay(acct, with_orders(d, acct.key, first), df, ST, TER, scale)
    assert again.result.monthly_wealth == first.result.monthly_wealth and again.solver is None
    bad = with_orders(d, acct.key, first)
    bad[1]["orders"][acct.key]["buys"] = {INDS[0]: 1.0 + sum(first.decisions[1].buys.values())}
    with pytest.raises(ValueError, match="orders differ"):
        R.replay(acct, bad, df, ST, TER, scale)


def test_p4_applies_committed_orders_and_solves_only_the_new_month() -> None:
    d = decides(3)
    df, scale = daily([pd.Period(x["origin"], "M") + 1 for x in d]), load_scale()
    p2 = R.replay(R.LiveAccount("P2", 500.0, 5.0), d, df, ST, TER, scale)
    acct = R.LiveAccount("P4", 500.0, 5.0)
    stored = with_orders(d, acct.key, p2)  # any committed orders: P4 must not re-solve them
    rep = R.replay(acct, stored, df, ST, TER, scale)
    assert [R.to_json(x) for x in rep.decisions] == [R.to_json(x) for x in p2.decisions]
    assert rep.solver is None
    new = R.replay(acct, [*stored[:2], d[2]], df, ST, TER, scale)  # newest month not committed
    assert new.decisions[:2] == p2.decisions[:2] and new.solver is not None
    assert new.solver["found"] and new.solver["status"] in {"optimal", "timelimit", "gaplimit"}
    with pytest.raises(ValueError, match="committed orders of every earlier month"):
        R.replay(acct, [d[0], *stored[1:]], df, ST, TER, scale)
