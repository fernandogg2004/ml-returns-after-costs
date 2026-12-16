"""Monthly bundles and bootstrap paths (docs/math/evaluation.md §2, §4).

The bundle of month m is resampled as one unit: the daily EUR returns of m (49 industries and
_MKT) together with the signals formed at origin m - 1: the target w*, the policy covariance
Sigma (D-007) and the forecast mu. Pairing month m's returns with origin m - 1's signals is what
keeps decisions free of look-ahead (a decision for month m sees only data up to m - 1).

Blocks, by bundle month (evaluation.md §2): K = 2000-02 .. 2011-12 (143), E = 2012-01 .. 2023-09
(141). The holdout starts 2023-10 and is never part of a block.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.policies.rules import Signals
from project.simulator.market import MarketPath, build_path

BLOCKS = {
    "K": (pd.Period("2000-02", "M"), pd.Period("2011-12", "M")),
    "E": (pd.Period("2012-01", "M"), pd.Period("2023-09", "M")),
}
MARKET = "_MKT"


def block_months(block: str) -> pd.PeriodIndex:
    lo, hi = BLOCKS[block]
    return pd.period_range(lo, hi, freq="M")


@dataclass(frozen=True)
class BundleStore:
    months: pd.PeriodIndex  # bundle months, in order
    daily: pd.DataFrame  # daily EUR returns of those months; columns: industries + _MKT
    industries: list[str]
    w_star: Mapping[tuple[str, float], np.ndarray]  # (model, gamma) -> (n_months, N)
    sigma: np.ndarray  # (n_months, N, N): covariance from origin m - 1
    mu: Mapping[str, np.ndarray]  # model -> (n_months, N): forecast from origin m - 1


def make_store(
    months: pd.PeriodIndex,
    daily: pd.DataFrame,
    targets: pd.DataFrame,
    sigma_by_origin: Mapping[pd.Period, np.ndarray],
    mu_by_origin: Mapping[str, pd.DataFrame],
) -> BundleStore:
    """Align every signal to its bundle month m from origin m - 1.

    targets: rows (origin 'YYYY-MM', model, gamma, industry, w) as in targets.parquet;
    sigma_by_origin: origin -> (N, N) in industry order; mu_by_origin: model -> DataFrame
    (index origins, columns industries).
    """
    inds = sorted(targets["industry"].unique())
    origins = [m - 1 for m in months]
    sel = daily.loc[pd.DatetimeIndex(daily.index).to_period("M").isin(months), [*inds, MARKET]]
    w = {}
    for key, grp in targets.groupby(["model", "gamma"]):
        model, gamma = str(grp["model"].iloc[0]), float(grp["gamma"].iloc[0])  # typed key
        tab = grp.pivot(index="origin", columns="industry", values="w")
        tab.index = pd.PeriodIndex(tab.index, freq="M")
        w[(model, gamma)] = tab.reindex(origins)[inds].to_numpy()
        if np.isnan(w[(model, gamma)]).any():
            raise ValueError(f"missing targets for some origins {key}")
    sigma = np.stack([sigma_by_origin[o] for o in origins])
    mu = {k: v.reindex(origins)[inds].to_numpy() for k, v in mu_by_origin.items()}
    if any(np.isnan(v).any() for v in mu.values()):
        raise ValueError("missing forecasts for some origins")
    return BundleStore(months, sel, inds, w, sigma, mu)


def path_from_indices(
    store: BundleStore,
    idx: np.ndarray,
    ter: Mapping[str, float],
    model: str,
    gamma: float,
    plan_dom: int = 2,
) -> tuple[MarketPath, Signals, np.ndarray]:
    """Simulator path, policy signals and forecasts for one index path (positions in months)."""
    idx = np.asarray(idx, dtype=int)
    src = [store.months[i] for i in idx]
    path = build_path(store.daily, src, ter, plan_dom=plan_dom)
    sig = Signals(store.industries, store.w_star[(model, gamma)][idx], store.sigma[idx])
    return path, sig, store.mu[model][idx]
