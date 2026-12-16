"""The live record: an append-only, hash-chained log and the account replay
(docs/math/live_record.md §2-§3, §7 l2-l3).

Record lines (JSON, one per line, in commit order):
  decide  origin m: the vintage, the committed signals (M5/M3/M0 forecasts, w* per gamma, Sigma)
          and each account's intended holdings for month m + 1 (previewed at end-of-m prices).
  settle  month n: the daily EUR returns of n (industries and _MKT) from the first vintage that
          contains n. They are never revised later (§3).
Every line carries ``prev``, the SHA-256 of the previous line's text, so editing or removing a
line breaks every later hash (``verify_chain``).

Account state is never stored: ``replay`` re-runs the frozen simulator (run_path) from the first
origin over every settled month, with the committed signals of each origin and the stored
daily returns. A decision therefore depends only on committed inputs and on prices of its own
month, as in every earlier phase.

Each decide entry also commits every account's orders for month m + 1 (``orders``) and P4's
solver report (``solver``). P4 solves under a wall-clock limit, so its answer depends on the
machine and its load (§5): the replay applies P4's committed orders and never solves an earlier
month again. P0-P3 are deterministic: the replay recomputes them and refuses to continue if they
differ from the committed orders by more than ORDER_TOL (a causality check on every run).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project.evaluation.bundles import MARKET
from project.evaluation.harness import Setting, check_group, costs_for, make_policy
from project.policies.p4 import P4
from project.policies.rules import Signals
from project.simulator.engine import Account, Decision
from project.simulator.market import MarketPath, build_path
from project.simulator.run import PathResult, run_path
from project.simulator.tax import Brackets

GENESIS = "0" * 64
ORDER_TOL = 1e-8  # EUR or units: P0-P3 recomputed orders vs committed ones


def _digest(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def verify_chain(path: Path) -> list[str]:
    """Problems with the chain (empty: intact): each line's prev must hash the line before."""
    prev, out = GENESIS, []
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    for i, line in enumerate(lines):
        if json.loads(line).get("prev") != prev:
            out.append(f"line {i + 1}: prev does not match line {i}")
        prev = _digest(line)
    return out


def append(path: Path, entry: Mapping[str, Any]) -> str:
    """Append one entry with its prev hash; refuse if the existing chain is broken."""
    if problems := verify_chain(path):
        raise ValueError(f"record chain broken: {problems}")
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    line = json.dumps({**entry, "prev": _digest(lines[-1]) if lines else GENESIS},
                      sort_keys=True, separators=(",", ":"))  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
    return _digest(line)


@dataclass(frozen=True)
class LiveAccount:
    policy: str
    c0: float
    gamma: float

    @property
    def key(self) -> str:
        return f"{self.policy}|{self.c0:g}|{self.gamma:g}"


def daily_frame(settles: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Stored daily EUR returns of settled months as one frame (rows: dates, columns: assets)."""
    parts = [pd.DataFrame(s["daily_eur"]["data"], index=pd.DatetimeIndex(s["daily_eur"]["dates"]),
                          columns=s["daily_eur"]["assets"]) for s in settles]  # fmt: skip
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def placeholder(month: pd.Period, assets: Sequence[str]) -> pd.DataFrame:
    """Zero returns on the weekdays of ``month``: executions there happen at end-of-(m) prices,
    which is how intended holdings are previewed before month m + 1 is known (§2)."""
    days = pd.bdate_range(month.start_time, month.end_time.normalize())
    return pd.DataFrame(0.0, index=days, columns=list(assets))


def to_json(d: Decision) -> dict[str, dict[str, float]]:
    return {"plan": d.plan, "buys": d.buys, "sells": d.sells}


def from_json(o: Mapping[str, Mapping[str, float]]) -> Decision:
    return Decision(plan=dict(o["plan"]), buys=dict(o["buys"]), sells=dict(o["sells"]))


def order_gap(a: Decision, b: Decision) -> float:
    """Largest absolute difference over every order of a and b (absent = 0)."""
    pairs = ((a.plan, b.plan), (a.buys, b.buys), (a.sells, b.sells))
    return max((abs(x.get(k, 0.0) - y.get(k, 0.0)) for x, y in pairs for k in x | y), default=0.0)


@dataclass(frozen=True)
class Replay:
    result: PathResult
    decisions: list[Decision]  # the orders of each replayed month (committed or computed)
    solver: dict[str, Any] | None  # P4's report for a month solved in this replay
    holdings: dict[str, float]  # units per asset after the last month's executions
    values: dict[str, float]  # EUR value of those units at the last month's close
    cash: float
    path: MarketPath


def replay(
    acct: LiveAccount,
    decides: Sequence[Mapping[str, Any]],
    daily: pd.DataFrame,
    st: Setting,
    ter: Mapping[str, float],
    scale: Brackets,
) -> Replay:
    """run_path over the months decides[k]['origin'] + 1, k = 0..K-1, with the committed signals.

    daily must hold every one of those months (stored settlements, plus a placeholder for a
    preview). Same call as harness.wealth / realized.run_recorded, so the frozen engine decides."""
    if not decides:
        raise ValueError("no decision to replay")
    inds = list(decides[0]["industries"])
    months = [pd.Period(d["origin"], "M") + 1 for d in decides]
    if any(b != a + 1 for a, b in pairwise(months)):
        raise ValueError("decided origins must be consecutive")
    g = f"{acct.gamma:g}"
    sig = Signals(inds, np.array([d["w_star"][g] for d in decides]),
                  np.array([d["sigma"] for d in decides]))  # fmt: skip
    mu = np.array([d["mu"]["M5_lgbm"] for d in decides])
    committed = [d.get("orders", {}).get(acct.key) for d in decides]
    if acct.policy == "P4" and any(o is None for o in committed[:-1]):
        raise ValueError(f"{acct.key}: P4 needs the committed orders of every earlier month")
    path = build_path(daily[[*inds, MARKET]], months, ter, plan_dom=st.plan_dom, start=months[0])
    snap: dict[str, Any] = {}

    def record(k: int, a: Account, p: MarketPath) -> None:
        if k == len(months) - 1:
            snap["holdings"] = {x: a.lots.holdings(x) for x in a.lots.lots}
            snap["cash"] = a.cash

    pol = make_policy(acct.policy, sig, mu, acct.c0, st, scale)
    used: list[Decision] = []
    solver: dict[str, Any] = {}

    def decide(k: int, a: Account, p: MarketPath) -> Decision:
        got = committed[k]
        if got is not None and acct.policy == "P4":
            d = from_json(got)  # never solve an earlier P4 month again
        else:
            d = pol(k, a, p)
            if got is not None and (gap := order_gap(d, from_json(got))) > ORDER_TOL:
                raise ValueError(f"{acct.key} month {months[k]}: orders differ by {gap:.3g}")
            if isinstance(pol, P4):
                sol = pol.solves[-1]
                solver.update(status=sol.status, objective=sol.objective, bound=sol.bound,
                              seconds=sol.seconds, found=sol.found,
                              fallback=k in pol.fallbacks)  # fmt: skip
        used.append(d)
        return d

    res = run_path(path, decide, acct.c0, st.a,
                   costs_for(acct.policy, st), scale, tax_on=st.tax_on, readings=st.readings,
                   two_month=st.two_month, record=record)  # fmt: skip
    assert res.account is not None
    check_group(acct.policy, res.account.log)
    held = {k: float(v) for k, v in snap["holdings"].items() if v > 0}
    close = int(path.last_day[-1])
    values = {k: u * path.price(close, k) for k, u in held.items()}
    return Replay(res, used, solver or None, held, values, float(snap["cash"]), path)
