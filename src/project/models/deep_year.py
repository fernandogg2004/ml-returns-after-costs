"""One refit year of the deep return models: grids, selection, forecasts (deep_forecasting.md §2-4).

For every configuration the 5 seeds are averaged on the forecast (never on loadings or factors,
which are identified only up to rotation, §3.3). The configuration with the lowest validation
loss of that average is selected; nothing is refitted on validation data (D-005).
  NN1..NN5   best (kappa, lr) at each depth        NN_star   best over depths too
  CA_star    best (architecture, K, kappa) by the FORECAST loss, lambda from training labels;
             test forecasts use lambda = mean factor over training and validation labels
  CA_macro   CA_star's configuration, lambda_t = ridge of f on the macro states (descriptive)
  CA_recon   CA_star's reconstruction, uses month t + 1 returns: total R^2 only, not a forecast
Jobs are independent and single-threaded, so results do not depend on the number of workers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from project.models import deep_nets as N
from project.models.adapters import RIDGE_GRID
from project.models.deep_data import Months, Scale, build, month_loss
from project.models.linear import ridge_path

KAPPAS = (1e-5, 1e-4, 1e-3, 1e-2)  # 1e-2 added on the development block (spec §4)
MAX_EPOCHS = {"nn": N.MAX_EPOCHS, "ca": 400}  # 400: CA0 had not converged at 100 (spec §4)
MapFn = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


@dataclass(frozen=True)
class Config:
    kind: str  # "nn" or "ca"
    depth: int  # hidden layers, sizes PYRAMID[:depth]; CA0..CA3 are depths 0..3
    k: int  # factors (CA only)
    kappa: float
    lr: float


NN_GRID = [Config("nn", d, 0, a, lr) for d, a, lr in product(range(1, 6), KAPPAS, (1e-3, 1e-2))]
CA_GRID = [Config("ca", d, k, a, 1e-3) for d, k, a in product(range(4), (1, 3, 5), KAPPAS)]
SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Job:
    cfg: Config
    tr: Months
    va: Months
    te: Months
    seeds: tuple[int, ...]
    max_epochs: int


def macro_premia(f: np.ndarray, x_tr: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Ridge prediction of each factor from standardized macro states: (penalties, T_new, K)."""
    out = [[fit.predict(x_new) for fit in ridge_path(x_tr, f[:, j], RIDGE_GRID)]
           for j in range(f.shape[1])]  # fmt: skip
    return np.moveaxis(np.array(out), 0, 2)


def run_job(job: Job) -> dict[str, Any]:
    """Seed-averaged outputs of one configuration, in units of s."""
    c, sc = job.cfg, Scale.of(job.tr)
    tr, va = (N.tensors(m, sc, True) for m in (job.tr, job.va))
    # forecasts are made for every existing row, labelled or not
    va_all, te_all = (N.tensors(m, sc, False) for m in (job.va, job.te))
    acc: dict[str, list[np.ndarray]] = {}
    epochs = []
    for seed in job.seeds:
        fit = N.train(c.kind, N.PYRAMID[: c.depth], c.k, c.kappa, c.lr, tr, va, seed,
                      max_epochs=job.max_epochs)  # fmt: skip
        epochs.append(fit.best_epoch)
        if c.kind == "nn":
            out = {"va": N.predict(fit.net, va_all), "te": N.predict(fit.net, te_all)}
        else:
            b_va, b_te = N.loadings(fit.net, va_all), N.loadings(fit.net, te_all)
            f_tr, f_va = N.factors(fit.net, tr), N.factors(fit.net, va)
            xs = [(m.x - sc.x_mean) / sc.x_sd for m in (job.tr, job.va, job.te)]
            x_tr = xs[0][job.tr.fit_mask.any(1)]  # months kept in f_tr
            lam = np.r_[f_tr, f_va].mean(0)
            f_te = N.factors(fit.net, te_all)  # month t + 1 returns: reconstruction only
            out = {"va": b_va @ f_tr.mean(0), "te": b_te @ lam,
                   "va_macro": np.einsum("tnk,ptk->ptn", b_va, macro_premia(f_tr, x_tr, xs[1])),
                   "te_macro": np.einsum("tnk,ptk->ptn", b_te, macro_premia(f_tr, x_tr, xs[2])),
                   "te_recon": np.einsum("tnk,tk->tn", b_te, f_te)}  # fmt: skip
        for key, v in out.items():
            acc.setdefault(key, []).append(v)
    mean = {k: np.mean(v, axis=0) for k, v in acc.items()}
    return {"cfg": c, "epochs": epochs, "seed_sd": np.std(acc["te"], axis=0), **mean}


def val_loss(va: Months, pred: np.ndarray, s: float) -> float:
    """Mean over months of the cross-sectional MSE, in return units squared."""
    return float(np.nanmean(month_loss(va.y, s * pred, va.fit_mask)))


def run_year(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, map_fn: MapFn = map,
             nn_grid: list[Config] = NN_GRID, ca_grid: list[Config] = CA_GRID,
             seeds: tuple[int, ...] = SEEDS, max_epochs: int | None = None,
             ) -> tuple[pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """(forecasts for the test rows in return units, selection record)."""
    tr, va, te = build(train), build(val), build(test)
    s = Scale.of(tr).s
    res = list(map_fn(run_job, [Job(c, tr, va, te, seeds, max_epochs or MAX_EPOCHS[c.kind])
                                for c in [*nn_grid, *ca_grid]]))  # fmt: skip
    for r in res:
        r["val"] = val_loss(va, r["va"], s)
    chosen: dict[str, dict[str, Any]] = {}
    for d in sorted({c.depth for c in nn_grid}):
        chosen[f"NN{d}"] = min((r for r in res if r["cfg"].kind == "nn" and r["cfg"].depth == d),
                               key=lambda r: r["val"])  # fmt: skip
    if nn_grid:
        chosen["NN_star"] = min((r for r in res if r["cfg"].kind == "nn"), key=lambda r: r["val"])
    if ca_grid:
        chosen["CA_star"] = min((r for r in res if r["cfg"].kind == "ca"), key=lambda r: r["val"])
    out = {name: te.to_series(s * r["te"]) for name, r in chosen.items()}
    rec: dict[str, Any] = {name: {**vars(r["cfg"]), "val": r["val"], "epochs": r["epochs"],
                                  "seed_sd": float(s * r["seed_sd"][te.mask].mean())}
                           for name, r in chosen.items()}  # fmt: skip
    rec["zero_val"] = val_loss(va, np.zeros_like(va.y), s)
    if ca_grid:
        r = chosen["CA_star"]
        losses = [val_loss(va, p, s) for p in r["va_macro"]]
        j = int(np.argmin(losses))
        rec["CA_macro"] = {"penalty": RIDGE_GRID[j], "val": losses[j]}
        out["CA_macro"] = te.to_series(s * r["te_macro"][j])
        out["CA_recon"] = te.to_series(s * r["te_recon"])
    return pd.DataFrame(out), rec
