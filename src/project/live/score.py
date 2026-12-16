"""Scoring the live record (docs/math/live_record.md §2-§3, §7 l3). Descriptive only.

Derived entirely from the record, so it is rebuilt on every run and never edited by hand:
  monthly  one row per account and settled month: mark-to-mid value, contribution, monthly TWR.
  summary  one row per account at the last settled month: after-tax liquidation value, paid in,
           fees, spread cost, taxes, orders
           (fees, spread and orders include the terminal liquidation).
  ic       one row per settled month: Spearman IC of the committed M5 and M3 forecasts with the
           frozen panel's label (r_next_dm), and whether the month is prospective.
A month n is prospective when condition (ii) of Proposition 1 holds: origin n - 1 was decided
from a vintage whose last complete month was n - 1 (not late), and that decision was committed
before the settle entry of n.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from project.evaluation.harness import Setting
from project.evaluation.performance import twr_returns
from project.live import record as R
from project.simulator.tax import Brackets


def prospective(dec: Mapping[str, Any], stl: Mapping[str, Any]) -> bool:
    """Condition (ii) for month stl['month'] decided by dec (origin = month - 1)."""
    return (
        (not dec["late"])
        and dec["last_complete"] == dec["origin"]
        and (dec["committed_utc"] < stl["committed_utc"])
    )


def pairs(rec: Sequence[Mapping[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(decide of origin n - 1, settle of n) for every settled month, in order."""
    dec = {e["origin"]: e for e in rec if e["kind"] == "decide"}
    out = []
    for s in (e for e in rec if e["kind"] == "settle"):
        origin = str(pd.Period(s["month"], "M") - 1)
        if origin not in dec:
            raise ValueError(f"settled {s['month']} without a decision at {origin}")
        out.append((dict(dec[origin]), dict(s)))
    return out


def ic_table(rec: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for d, s in pairs(rec):
        lab = np.array([np.nan if x is None else x for x in s["label"]], dtype=float)
        ok = ~np.isnan(lab)
        row: dict[str, Any] = {"month": s["month"], "prospective": prospective(d, s)}
        for m in ("M5_lgbm", "M3_ridge"):
            row[f"ic_{m}"] = float(spearmanr(np.array(d["mu"][m])[ok], lab[ok])[0])
        rows.append(row)
    return pd.DataFrame(rows)


def accounts(
    rec: Sequence[Mapping[str, Any]],
    accts: Sequence[R.LiveAccount],
    setting: Callable[[float], Setting],
    ter: Mapping[str, float],
    scale: Brackets,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(monthly, summary) for every account over the settled months."""
    pr = pairs(rec)
    if not pr:
        return pd.DataFrame(), pd.DataFrame()
    decides, settles = [d for d, _ in pr], [s for _, s in pr]
    daily = R.daily_frame(settles)
    monthly, summary = [], []
    for a in accts:
        st = setting(a.gamma)
        rep = R.replay(a, decides, daily, st, ter, scale)
        res, acct = rep.result, rep.result.account
        assert acct is not None
        flows = np.full(len(settles), st.a)
        flows[0] += a.c0
        r = twr_returns(np.array(res.monthly_wealth), flows)
        base = {"account": a.key, "policy": a.policy, "c0": a.c0, "gamma": a.gamma}
        rows = zip(pr, res.monthly_wealth, flows, r, strict=True)
        monthly += [base | {"month": s["month"], "value": v, "flow": f, "twr": x,
                            "prospective": prospective(d, s)}
                    for (d, s), v, f, x in rows]  # fmt: skip
        summary.append(base | {
            "through": settles[-1]["month"], "months": len(settles),
            "liquidation_value": res.wealth_after_tax, "paid_in": float(flows.sum()),
            "fees": acct.fees, "spread": acct.spread_cost, "taxes": float(sum(res.taxes.values())),
            "orders": sum(len(v) for v in acct.log.values()),
        })  # fmt: skip
    return pd.DataFrame(monthly), pd.DataFrame(summary)
