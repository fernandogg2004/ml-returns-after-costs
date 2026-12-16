"""Model adapters M0-M5 for the walk-forward driver (return_forecasting.md §2, §5).

Each adapter has the signature fit_predict(train, val, test) -> (forecasts for test rows, meta).
Refit rule (D-005): fit on training rows only; choose hyperparameters (and LightGBM's number of
trees) on validation by the mean over months of the cross-sectional MSE. Rows with a missing
target are dropped from fitting and from the validation loss, never from the test forecasts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from project.models.linear import LinearFit, elastic_net, lambda_max, ridge_path

TARGET = "r_next_dm"
CHARS = ["mom", "rev", "vol1", "vol12", "beta", "bm", "size", "nfirms"]
LINEAR_X = [f"z_{c}" for c in CHARS] + [
    f"miss_{c}" for c in ["vol12", "beta", "bm", "size", "nfirms"]
]
OLS3_X = ["z_mom", "z_bm", "z_size"]
LGBM_X = [f"z_{c}" for c in CHARS] + ["term", "def", "mvol"]
RIDGE_GRID = [10.0**e for e in np.arange(-2.0, 4.01, 0.5)]  # 13 values
EN_ALPHAS = (0.1, 0.5, 0.9)
LGBM_GRID: list[dict[str, Any]] = [
    {"num_leaves": a, "min_data_in_leaf": b, "learning_rate": c, "feature_fraction": d}
    for a, b, c, d in product((3, 7, 15), (200, 1000), (0.01, 0.05), (0.5, 1.0))
]  # 24 configurations

Meta = dict[str, object]


def monthly_mse(df: pd.DataFrame, pred: np.ndarray) -> float:
    """Mean over months of the cross-sectional mean squared error (the H2 loss)."""
    err = pd.Series((df[TARGET].to_numpy() - pred) ** 2, index=df.index)
    return float(err.groupby(level="month").mean().mean())


def _xy(df: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d = df.dropna(subset=[TARGET])
    if d.empty:
        raise ValueError("a fitting or validation block has no rows with a target")
    return d[list(cols)].to_numpy(dtype=float), d[TARGET].to_numpy(dtype=float), d


def zero(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.Series, Meta]:
    return pd.Series(0.0, index=te.index), {}


def hist_mean(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.Series, Meta]:
    """Industry's mean target over all labels known by Dec y-1 (train and validation)."""
    known = pd.concat([tr, va])[TARGET].dropna()
    means = known.groupby(level="industry").mean()
    ind = te.index.get_level_values("industry")
    return pd.Series(means.reindex(ind).fillna(0.0).to_numpy(), index=te.index), {}


def _select_linear(
    fits: list[LinearFit], params: list[object], cols: Sequence[str], va: pd.DataFrame
) -> tuple[LinearFit, Meta]:
    xv, _, dv = _xy(va, cols)
    losses = [monthly_mse(dv, f.predict(xv)) for f in fits]
    k = int(np.argmin(losses))
    return fits[k], {"param": params[k], "val_loss": losses[k], "n_configs": len(fits)}


def ols3(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.Series, Meta]:
    x, y, _ = _xy(tr, OLS3_X)
    fit = ridge_path(x, y, [0.0])[0]  # lam = 0: OLS via the same SVD code path
    return pd.Series(fit.predict(te[OLS3_X].to_numpy(dtype=float)), index=te.index), {}


def ridge(
    tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, grid: Sequence[float] = RIDGE_GRID
) -> tuple[pd.Series, Meta]:
    x, y, _ = _xy(tr, LINEAR_X)
    fit, meta = _select_linear(ridge_path(x, y, list(grid)), list(grid), LINEAR_X, va)
    return pd.Series(fit.predict(te[LINEAR_X].to_numpy(dtype=float)), index=te.index), meta


def enet(
    tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, n_lambda: int = 13
) -> tuple[pd.Series, Meta]:
    x, y, _ = _xy(tr, LINEAR_X)
    fits: list[LinearFit] = []
    params: list[object] = []
    for a in EN_ALPHAS:
        lams = lambda_max(x, y, a) * np.logspace(0, -3, n_lambda)
        warm = None
        for lam in lams:  # warm starts along the decreasing path
            f = elastic_net(x, y, float(lam), a, warm=warm)
            warm = f.coef
            fits.append(f)
            params.append((a, float(lam)))
    fit, meta = _select_linear(fits, params, LINEAR_X, va)
    return pd.Series(fit.predict(te[LINEAR_X].to_numpy(dtype=float)), index=te.index), meta


def lightgbm(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    grid: Sequence[dict[str, Any]] = LGBM_GRID,
    seed: int = 0,
    max_trees: int = 2000,
) -> tuple[pd.Series, Meta]:
    x, y, _ = _xy(tr, LGBM_X)
    xv, yv, dv = _xy(va, LGBM_X)
    best: tuple[float, Any, dict[str, Any]] | None = None
    for cfg in grid:
        params = {
            "objective": "regression",
            "lambda_l2": 1.0,
            "verbosity": -1,
            "seed": seed,
            "deterministic": True,
            "num_threads": 1,
            "force_row_wise": True,
            **cfg,
        }
        booster = lgb.train(
            params,
            lgb.Dataset(x, y),
            num_boost_round=max_trees,
            valid_sets=[lgb.Dataset(xv, yv)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pv = np.asarray(booster.predict(xv, num_iteration=booster.best_iteration), dtype=float)
        loss = monthly_mse(dv, pv)
        if best is None or loss < best[0]:
            best = (loss, booster, cfg)
    assert best is not None
    loss, booster, cfg = best
    pred = booster.predict(te[LGBM_X].to_numpy(dtype=float), num_iteration=booster.best_iteration)
    meta: Meta = {
        "param": cfg,
        "trees": booster.best_iteration,
        "val_loss": loss,
        "n_configs": len(grid),
    }
    return pd.Series(np.asarray(pred, dtype=float), index=te.index), meta


MODELS: dict[str, Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[pd.Series, Meta]]] = {
    "M0_zero": zero,
    "M1_histmean": hist_mean,
    "M2_ols3": ols3,
    "M3_ridge": ridge,
    "M4_enet": enet,
    "M5_lgbm": lightgbm,
}
