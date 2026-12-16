"""One policy on one index path, observed month by month (docs/math/diagnostics.md §0-§5.1).

The realized path of a block is the index path 0..T-1: the actual chronology, with the decision
in month m reading the bundle of origin m - 1, as in every simulated path (no new information).
`run_recorded` makes exactly the run_path call of harness.wealth, plus the WeightRecorder hook,
so its W_T equals the harness's (tested). `metrics` turns the series into §2-§3 quantities and
`window` restricts them to a stress window (§3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.evaluation.bundles import BundleStore, path_from_indices
from project.evaluation.decomposition import accounting
from project.evaluation.harness import Setting, check_group, costs_for, make_policy
from project.evaluation.performance import annualized, max_drawdown, mwr, twr_returns
from project.evaluation.transfer import WeightRecorder
from project.simulator.run import run_path
from project.simulator.tax import Brackets


@dataclass(frozen=True)
class PathReport:
    policy: str
    c0: float
    months: pd.PeriodIndex  # source month of each path month
    values: np.ndarray  # V_k, mark-to-mid at month ends
    flows: np.ndarray  # f_k = a + C0 1{k = 0}
    wealth: float  # W_T, after liquidation and tax
    weights: np.ndarray  # (H, N) invested industry weights at the plan day (NaN: none invested)
    cash_share: np.ndarray  # (H,)
    mu: np.ndarray  # (H, N) forecast used in each month (origin m - 1)
    sigma: np.ndarray  # (H, N, N) policy covariance used in each month
    costs: dict[str, float]  # accounting terms (decomposition.accounting) + order counts
    violation: bool


def run_recorded(store: BundleStore, idx: np.ndarray, name: str, c0: float, st: Setting,
                 ter: Mapping[str, float], scale: Brackets) -> PathReport:  # fmt: skip
    idx = np.asarray(idx, dtype=int)
    path, sig, mu = path_from_indices(store, idx, ter, st.model, st.gamma, st.plan_dom)
    rec = WeightRecorder(store.industries)
    c = costs_for(name, st)
    res = run_path(path, make_policy(name, sig, mu, c0, st, scale), c0, st.a, c, scale,
                   tax_on=st.tax_on, readings=st.readings, two_month=st.two_month,
                   record=rec)  # fmt: skip
    acct = res.account
    assert acct is not None
    check_group(name, acct.log)
    terms = {} if res.violation else accounting(res, c)
    terms |= {"orders": float(sum(len(v) for v in acct.log.values())),
              "turnover_eur": float(sum(t.gross for v in acct.log.values() for t in v)),
              "dropped": float(acct.dropped), "plan_skips": float(acct.plan_skips),
              "forced_sales": float(res.forced_sales)}  # fmt: skip
    flows = np.full(len(idx), st.a)
    flows[0] += c0
    return PathReport(name, c0, store.months[idx], np.array(res.monthly_wealth), flows,
                      res.wealth_after_tax, np.array(rec.weights), np.array(rec.cash_share),
                      mu, store.sigma[idx], terms, res.violation)  # fmt: skip


def returns(rep: PathReport, after_tax: bool = True) -> np.ndarray:
    """Monthly TWR returns; with after_tax the last month ends at W_T instead of V_{H-1}."""
    v = rep.values.copy()
    if after_tax:
        v[-1] = rep.wealth
    return twr_returns(v, rep.flows)


def metrics(rep: PathReport) -> dict[str, float]:
    """§2-§3 for one path: TWR (pre- and after-liquidation), MWR, MDD, annual turnover."""
    r = returns(rep)
    h = len(r)
    return {"twr": annualized(r), "twr_pre": annualized(returns(rep, after_tax=False)),
            "mwr": mwr(rep.flows, rep.wealth), "mdd": max_drawdown(r),
            "turnover": rep.costs["turnover_eur"] / rep.values.mean() * 12 / h,
            "wealth": rep.wealth, "paid": float(rep.flows.sum())}  # fmt: skip


def window(rep: PathReport, lo: str, hi: str) -> dict[str, float]:
    """Cumulative TWR and drawdown within months lo..hi (inclusive), pre-liquidation returns."""
    sel = (rep.months >= pd.Period(lo, "M")) & (rep.months <= pd.Period(hi, "M"))
    if not sel.any():
        raise ValueError(f"no path month in {lo}..{hi}")
    r = returns(rep, after_tax=False)[sel]
    return {"cum": float(np.prod(1 + r) - 1), "mdd": max_drawdown(r), "months": float(sel.sum())}
