"""Walk-forward protocol of the deep volatility models (h3_deep_volatility.md §4).

For test year Y (refit each January, as GARCH):
  train  = origins whose target month t+1 lies in [Jan Y-10, Dec Y-3]   (8 years)
  valid  = origins whose target month t+1 lies in [Jan Y-2,  Dec Y-1]   (2 years)
  test   = origins whose target month t+1 lies in year Y (origins Dec Y-1 .. Nov Y)
Every training label precedes every validation label, and every validation label precedes the
test year (purge = 1 month, the label horizon). Inputs may overlap; labels may not.
H in HIDDEN is chosen by the validation QLIKE of the 5-seed ensemble; nothing else is tuned.
The (H, seed) fits are independent and run in separate processes, each single-threaded, so
the result does not depend on the number of workers (V4).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.risk import deep_models as M
from project.risk.deep_data import Samples, qlike

HIDDEN = (16, 32)
SEEDS = (0, 1, 2, 3, 4)


def split(s: Samples, year: int, train_years: int = 8, valid_years: int = 2,
          test_years: int = 1) -> tuple[Samples, Samples, Samples]:  # fmt: skip
    """(train, valid, test) by target month t + 1; see the module docstring.
    test_years > 1 is only used by the simulation check (V2)."""
    target_year = (s.origin + 1).year.to_numpy()
    v0 = year - valid_years
    tr = (target_year >= v0 - train_years) & (target_year < v0)
    va = (target_year >= v0) & (target_year < year)
    te = (target_year >= year) & (target_year < year + test_years)
    return s.select(tr), s.select(va), s.select(te)


def _job(args: tuple[str, int, int, Samples, Samples, Samples, int, int]
         ) -> tuple[int, int, np.ndarray, np.ndarray, int]:  # fmt: skip
    kind, hidden, seed, tr, va, te, max_epochs, patience = args
    fit = M.train(kind, hidden, tr, va, seed, max_epochs, patience)
    return (hidden, seed, M.predict_g(kind, hidden, fit.state, va),
            M.predict_g(kind, hidden, fit.state, te), fit.best_epoch)  # fmt: skip


@dataclass(frozen=True)
class YearResult:
    year: int
    hidden: int  # chosen H
    val_qlike: dict[int, float]  # ensemble validation QLIKE per H
    best_epochs: dict[int, list[int]]
    test: Samples
    h: np.ndarray  # ensemble forecast for the test rows


def ensemble_qlike(g: np.ndarray, s: Samples) -> float:
    h = M.forecast(g, s)
    ok = np.isfinite(s.rv_next) & (s.rv_next > 0)
    return float(np.mean(qlike(s.rv_next[ok], h[ok])))


def run_year(kind: str, s: Samples, year: int, workers: int = 10, hidden: tuple[int, ...] = HIDDEN,
             seeds: tuple[int, ...] = SEEDS, max_epochs: int = M.MAX_EPOCHS,
             patience: int = M.PATIENCE, train_years: int = 8, valid_years: int = 2,
             test_years: int = 1) -> YearResult:  # fmt: skip
    tr, va, te = split(s, year, train_years, valid_years, test_years)
    jobs = [(kind, h, k, tr, va, te, max_epochs, patience) for h in hidden for k in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_job, jobs))
    else:
        out = [_job(j) for j in jobs]
    gv = {h: np.array([o[2] for o in out if o[0] == h]) for h in hidden}
    gt = {h: np.array([o[3] for o in out if o[0] == h]) for h in hidden}
    vq = {h: ensemble_qlike(gv[h], va) for h in hidden}
    best = min(hidden, key=lambda h: (vq[h], h))  # ties -> the smaller network
    epochs = {h: [o[4] for o in out if o[0] == h] for h in hidden}
    return YearResult(year, best, vq, epochs, te, M.forecast(gt[best], te))


def as_frame(results: list[YearResult]) -> pd.DataFrame:
    """Long table: origin, industry, h, rv_next, year, hidden."""
    parts = [pd.DataFrame({"origin": r.test.origin.astype(str), "industry": r.test.industry,
                           "h": r.h, "rv_next": r.test.rv_next, "year": r.year,
                           "hidden": r.hidden}) for r in results]  # fmt: skip
    return pd.concat(parts, ignore_index=True)
