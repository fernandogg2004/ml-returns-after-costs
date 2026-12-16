"""Ridge and elastic net (return_forecasting.md §3).

Ridge (per-observation scaling):  min_b (1/n)||y - a - Xb||^2 + lam ||b||^2.
  With X centered and X = U D V' (thin SVD):  b = V diag(d / (d^2 + n lam)) U' y_c,
  a = mean(y) - mean(X) b. No (X'X)^{-1} is ever formed; one SVD serves the whole lam grid.

Elastic net (Friedman, Hastie & Tibshirani 2010):
  min_b (1/(2n))||y - a - Xb||^2 + lam (alpha ||b||_1 + (1-alpha)/2 ||b||^2),
  cyclic coordinate descent with soft-thresholding on centered (optionally standardized)
  columns. At alpha = 0 it equals ridge with the same lam (multiply the objective by 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearFit:
    intercept: float
    coef: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.intercept + np.asarray(x, dtype=float) @ self.coef, dtype=float)


def ridge_path(x: np.ndarray, y: np.ndarray, lambdas: list[float]) -> list[LinearFit]:
    """Ridge fits for every lam in ``lambdas`` from a single SVD of the centered design."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    xm, ym = x.mean(axis=0), y.mean()
    u, d, vt = np.linalg.svd(x - xm, full_matrices=False)
    uty = u.T @ (y - ym)
    fits = []
    for lam in lambdas:
        coef = vt.T @ (d / (d**2 + n * lam) * uty)
        fits.append(LinearFit(float(ym - xm @ coef), coef))
    return fits


def _soft(z: float, t: float) -> float:
    return float(np.sign(z) * max(abs(z) - t, 0.0))


def elastic_net(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    alpha: float,
    *,
    standardize: bool = True,
    tol: float = 1e-9,
    max_iter: int = 10_000,
    warm: np.ndarray | None = None,
) -> LinearFit:
    """Coordinate descent. Constant columns get coefficient 0 (they carry no information)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = x.shape
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    sd = xc.std(axis=0)
    active = sd > 1e-12
    scale = np.where(active & standardize, sd, 1.0)
    xs = xc / scale
    col_ss = (xs**2).sum(axis=0) / n
    b = np.zeros(p) if warm is None else warm * scale  # warm start given on the original scale
    r = (y - ym) - xs @ b
    for _ in range(max_iter):
        max_change = 0.0
        for j in np.flatnonzero(active):
            old = b[j]
            rho = float(xs[:, j] @ r) / n + col_ss[j] * old
            b[j] = _soft(rho, lam * alpha) / (col_ss[j] + lam * (1.0 - alpha))
            if b[j] != old:
                r -= xs[:, j] * (b[j] - old)
                max_change = max(max_change, abs(b[j] - old))
        if max_change < tol:
            break
    else:
        raise RuntimeError("coordinate descent did not converge")
    coef = b / scale
    return LinearFit(float(ym - xm @ coef), coef)


def lambda_max(x: np.ndarray, y: np.ndarray, alpha: float, standardize: bool = True) -> float:
    """Smallest lam for which all elastic-net coefficients are zero (alpha > 0)."""
    xc = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    sd = xc.std(axis=0)
    xs = xc / np.where((sd > 1e-12) & standardize, sd, 1.0)
    yc = np.asarray(y, dtype=float) - np.mean(y)
    return float(np.max(np.abs(xs.T @ yc)) / (len(yc) * alpha))
