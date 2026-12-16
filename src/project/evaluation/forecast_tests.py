"""Forecast-comparison tests (return_forecasting.md §6).

Inputs are panels indexed by (month, industry); every statistic is first reduced to one number
per month (cross-sectional mean), so T months, not NT rows, is the sample size (derivations D2).

- Diebold-Mariano (1995): d_t = Lbar1_t - Lbar2_t; H1: E[d] > 0 (model 2 more accurate).
- Clark-West (2007), model 1 nested in model 2:
    f_{i,t} = (y - yhat1)^2 - [(y - yhat2)^2 - (yhat1 - yhat2)^2];  H1: E[fbar_t] > 0.
- Model Confidence Set (Hansen, Lunde & Nason 2011), T_max statistic with a stationary bootstrap.
One-sided p-values use the normal limit; HAC variance is Newey-West with the pre-registered lag.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from project.evaluation.bootstrap import stationary_indices
from project.evaluation.inference import hac_mean_test


def _monthly_mean(values: np.ndarray, index: pd.Index) -> np.ndarray:
    return pd.Series(values, index=index).groupby(level="month").mean().to_numpy()


def _one_sided(x: np.ndarray) -> dict[str, float]:
    mean, se, t, _ = hac_mean_test(x)
    return {"mean": mean, "se": se, "t": t, "p_one_sided": 0.5 * math.erfc(t / math.sqrt(2.0))}


def monthly_loss(y: pd.Series, yhat: pd.Series) -> np.ndarray:
    return _monthly_mean(((y - yhat) ** 2).to_numpy(), y.index)


def diebold_mariano(y: pd.Series, yhat1: pd.Series, yhat2: pd.Series) -> dict[str, float]:
    """One-sided DM test that model 2 has lower expected monthly squared error than model 1."""
    return _one_sided(monthly_loss(y, yhat1) - monthly_loss(y, yhat2))


def clark_west(y: pd.Series, yhat_small: pd.Series, yhat_big: pd.Series) -> dict[str, float]:
    """One-sided CW test; ``yhat_small`` comes from the nested (smaller) model."""
    f = (y - yhat_small) ** 2 - ((y - yhat_big) ** 2 - (yhat_small - yhat_big) ** 2)
    return _one_sided(_monthly_mean(f.to_numpy(), y.index))


def model_confidence_set(
    losses: pd.DataFrame, n_boot: int = 999, mean_block: float = 7.0, seed: int = 0
) -> pd.Series:
    """MCS p-values (HLN 2011, T_max): the (1-alpha) MCS is {models with p >= alpha}.

    Models are eliminated one at a time (the one with the largest t-statistic) until one is
    left; a model's p-value is the running maximum of the step p-values up to its elimination,
    and the last survivor has p = 1. Columns of ``losses`` are monthly losses per model.
    """
    rng = np.random.default_rng(seed)
    x = losses.to_numpy(dtype=float)
    idx = stationary_indices(x.shape[0], mean_block, n_boot, rng)
    alive = list(range(x.shape[1]))
    pvals = dict.fromkeys(alive, 1.0)
    running = 0.0
    while len(alive) > 1:
        sub = x[:, alive]
        d = sub - sub.mean(axis=1, keepdims=True)  # d_i,t = L_i,t - mean_j L_j,t
        dbar = d.mean(axis=0)
        boot = d[idx].mean(axis=1) - dbar  # (n_boot, m): recentred bootstrap means
        se = boot.std(axis=0, ddof=1)
        tstat = dbar / se
        p = float(((boot / se).max(axis=1) >= tstat.max()).mean())
        running = max(running, p)
        worst = alive[int(np.argmax(tstat))]
        pvals[worst] = running
        alive.remove(worst)
    return pd.Series([pvals[k] for k in range(x.shape[1])], index=losses.columns, name="mcs_p")
