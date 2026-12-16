"""Stationary bootstrap (Politis & Romano 1994) and HAC regression.

Stationary bootstrap: a resampled series is a concatenation of blocks that start at uniform
random positions and have geometric lengths with mean ``mean_block`` (wrapping around the
end of the sample). Conditional on the data the resampled series is strictly stationary.
It is reused later for the Δ(C) bands (preregistration §5), where whole months are resampled.
"""

from __future__ import annotations

import numpy as np


def stationary_indices(
    t: int, mean_block: float, n_boot: int, rng: np.random.Generator, length: int | None = None
) -> np.ndarray:
    """(n_boot, length) array of indices into a series of length t (Politis & Romano 1994).

    length defaults to t. A longer path keeps wrapping circularly (secondary_runs.md §7b); with
    length = t the generator is consumed exactly as before, so earlier draws are unchanged."""
    if mean_block < 1:
        raise ValueError("mean block length must be >= 1")
    n = t if length is None else length
    if n < 1:
        raise ValueError("path length must be >= 1")
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, t, n_boot)
    new_block = rng.random((n_boot, n)) < p
    starts = rng.integers(0, t, (n_boot, n))
    for s in range(1, n):
        idx[:, s] = np.where(new_block[:, s], starts[:, s], (idx[:, s - 1] + 1) % t)
    return idx


def hac_ols(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and Newey-West (HAC) standard errors.

    V = (X'X)^{-1} S (X'X)^{-1}, with S = sum over lags of Bartlett-weighted autocovariances of
    the scores x_t u_t (summed, not averaged). With X = QR, (X'X)^{-1} = R^{-1} R^{-T}, so
    V = R^{-1} (R^{-T} S R^{-1}) R^{-T}: only triangular solves with R, never X'X itself, whose
    condition number would be the square of cond(X).
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    t, k = x.shape
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    scores = x * (y - x @ coef)[:, None]
    s = np.zeros((k, k))
    for h in range(lag + 1):
        g = scores[h:].T @ scores[: t - h]
        s += g if h == 0 else (1.0 - h / (lag + 1.0)) * (g + g.T)
    _, r = np.linalg.qr(x)
    inner = np.linalg.solve(r.T, np.linalg.solve(r.T, s).T)  # R^{-T} S R^{-1} (S symmetric)
    v = np.linalg.solve(r, np.linalg.solve(r, inner).T)  # R^{-1} inner R^{-T}
    return coef, np.sqrt(np.diag(v))
