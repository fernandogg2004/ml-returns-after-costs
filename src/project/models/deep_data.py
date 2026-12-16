"""Month-by-industry arrays for the deep return models (deep_forecasting.md §1, §3.1).

A panel block becomes arrays with one row per month and one column per industry, because the
models demean across the whole month (M_t = I - 11'/N_t) and train on batches of whole months.
Rows that do not exist are masked, never imputed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.models.adapters import CHARS, TARGET

Z_COLS = [f"z_{c}" for c in CHARS]
D_COLS = [f"miss_{c}" for c in ["vol12", "beta", "bm", "size", "nfirms"]]
X_COLS = ["term", "def", "mvol"]


@dataclass(frozen=True)
class Months:
    z: np.ndarray  # (T, N, 8) rank scores, month-t information
    d: np.ndarray  # (T, N, 5) missing indicators
    x: np.ndarray  # (T, 3) macro states, raw units
    y: np.ndarray  # (T, N) demeaned return of month t + 1; NaN if unknown
    mask: np.ndarray  # (T, N) row exists in the panel
    row: np.ndarray  # (n_rows, 2) position (month, industry) of each panel row
    index: pd.Index  # the panel rows, in their original order

    @property
    def fit_mask(self) -> np.ndarray:
        """Rows usable for fitting or scoring: they exist and their label is known."""
        out: np.ndarray = self.mask & np.isfinite(self.y)
        return out

    def to_series(self, a: np.ndarray) -> pd.Series:
        return pd.Series(a[self.row[:, 0], self.row[:, 1]], index=self.index)


def build(df: pd.DataFrame) -> Months:
    months, inds = df.index.get_level_values("month"), df.index.get_level_values("industry")
    t, _ = pd.factorize(months, sort=True)
    i, names = pd.factorize(inds, sort=True)
    shape = (months.nunique(), len(names))
    mask = np.zeros(shape, dtype=bool)
    mask[t, i] = True

    def put(cols: list[str], fill: float) -> np.ndarray:
        a = np.full((*shape, len(cols)), fill)
        a[t, i] = df[cols].to_numpy(dtype=float)
        return a

    x = np.zeros((shape[0], len(X_COLS)))
    x[t] = df[X_COLS].to_numpy(dtype=float)  # common to every industry of the month
    z, d = put(Z_COLS, 0.0), put(D_COLS, 0.0)
    if not (np.isfinite(z).all() and np.isfinite(d).all() and np.isfinite(x).all()):
        raise ValueError("missing feature values must be handled before the deep models")
    return Months(z, d, x, put([TARGET], np.nan)[..., 0], mask, np.c_[t, i],
                  df.index)  # fmt: skip


def demean(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """M_t a over the valid rows of each month; a is (T, N) or (T, N, K); zero elsewhere."""
    m = mask if a.ndim == 2 else mask[..., None]
    v = np.where(m, a, 0.0)
    n = np.maximum(m.sum(1, keepdims=True), 1)  # a month with no valid row stays zero
    out: np.ndarray = np.where(m, v - v.sum(1, keepdims=True) / n, 0.0)
    return out


def managed_portfolios(m: Months) -> np.ndarray:
    """x_mp = argmin || M Z x - r ||, minimum-norm SVD solution, per month (T, 8).

    Row t contains returns of month t + 1: for estimation and reconstruction only (§3.2).
    NaN where the month has no known label.
    """
    ok = m.fit_mask
    zc, out = demean(m.z, ok), np.full((len(m.x), m.z.shape[2]), np.nan)
    for k in np.flatnonzero(ok.any(1)):
        out[k] = np.linalg.lstsq(zc[k, ok[k]], m.y[k, ok[k]], rcond=None)[0]
    return out


@dataclass(frozen=True)
class Scale:
    """Training-block scaling: s = sd of the target; mean and sd of the macro states."""

    s: float
    x_mean: np.ndarray
    x_sd: np.ndarray

    @staticmethod
    def of(tr: Months) -> Scale:
        sd = tr.x.std(0)
        return Scale(float(np.std(tr.y[tr.fit_mask])), tr.x.mean(0), np.where(sd > 0, sd, 1.0))


def month_loss(y: np.ndarray, pred: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Cross-sectional mean squared error per month (the H2 loss); NaN if no valid row."""
    n = ok.sum(1)
    sse = np.where(ok, (np.where(ok, y, 0.0) - pred) ** 2, 0.0).sum(1)
    out: np.ndarray = np.divide(sse, n, out=np.full(len(n), np.nan), where=n > 0)
    return out
