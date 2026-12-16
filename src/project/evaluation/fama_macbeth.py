"""Fama-MacBeth cross-sectional regressions (factor_research.md §3; derivations D2-D3).

Each month t:  y_{i,t+1} = g_{0,t} + sum_k g_{k,t} x_{k,i,t} + u_{i,t+1}, solved by least squares
via numpy.linalg.lstsq (SVD-based; never forms (Z'Z)^{-1}). Months whose design is rank
deficient get NaN slopes and are reported, not silently dropped. The FM estimate is the time
mean of the monthly slopes, with Newey-West standard errors (Proposition 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.evaluation.inference import hac_mean_test, nw_lag


@dataclass(frozen=True)
class FMResult:
    gammas: pd.DataFrame  # months x ["const", *features]
    condition: pd.Series  # 2-norm condition number of each month's design
    rank_deficient: list[pd.Period]
    summary: pd.DataFrame  # per coefficient: mean, se, t, p, n_months

    def stat(self, coef: str, field: str) -> float:
        """One summary cell as a float, e.g. stat("x0", "se")."""
        return float(self.summary[field].to_dict()[coef])


def monthly_slopes(
    panel: pd.DataFrame, features: list[str], target: str
) -> tuple[pd.DataFrame, pd.Series, list[pd.Period]]:
    cols = ["const", *features]
    rows: dict[pd.Period, np.ndarray] = {}
    cond: dict[pd.Period, float] = {}
    deficient: list[pd.Period] = []
    data = panel[[*features, target]].dropna()
    for month, g in data.groupby(level="month"):
        z = np.column_stack([np.ones(len(g)), g[features].to_numpy(dtype=float)])
        y = g[target].to_numpy(dtype=float)
        coef, _, rank, sv = np.linalg.lstsq(z, y, rcond=None)
        key = pd.Period(str(month), "M")
        cond[key] = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        if rank < z.shape[1]:
            deficient.append(key)
            coef = np.full(z.shape[1], np.nan)
        rows[key] = coef
    gammas = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    gammas.index = pd.PeriodIndex(gammas.index, freq="M")
    return gammas, pd.Series(cond, name="condition"), deficient


def fama_macbeth(
    panel: pd.DataFrame, features: list[str], target: str, lag: int | None = None
) -> FMResult:
    gammas, condition, deficient = monthly_slopes(panel, features, target)
    usable = gammas.dropna()
    lag = nw_lag(len(usable)) if lag is None else lag
    stats = {c: hac_mean_test(usable[c].to_numpy(), lag) for c in usable.columns}
    summary = pd.DataFrame(stats, index=["mean", "se", "t", "p"]).T
    summary["n_months"] = len(usable)
    return FMResult(gammas, condition, deficient, summary)
