"""CRRA certainty equivalent and its Monte Carlo standard error (docs/math/evaluation.md §3).

    CE_gamma = U^{-1}( mean_m U(W_m) ),  U(W) = W^{1-gamma} / (1-gamma)  (log W for gamma = 1).

For gamma != 1, CE = (mean W^{1-gamma})^{1/(1-gamma)} is evaluated through log-sum-exp,
    CE = exp( (LSE_m((1-gamma) log W_m) - log M) / (1-gamma) ),
so W^{1-gamma} never over- or underflows (e.g. gamma = 10 and W = 1e-40). CE is homogeneous of
degree 1 in W, hence free of the money unit.
Lemma 1 (evaluation.md): for gamma >= 1 a single W_m <= 0 makes the mean utility -inf, so CE = 0.
MC standard error (delta method): with z_m = W_m^{1-gamma} and m = mean z,
    se(CE) = |CE| / |1-gamma| * sd(z) / (m sqrt(M)),   and  CE * sd(log W) / sqrt(M) at gamma = 1;
sd(z)/m is scale-free and computed on z / max z.
Paired difference on common paths (evaluation.md §6.1, approximation: first order in 1/M):
    se(CE_a - CE_b) = sd_m( CE_a z_am / m_a - CE_b z_bm / m_b ) / (|1-gamma| sqrt(M)),
    and sd_m( CE_a log W_am - CE_b log W_bm ) / sqrt(M) at gamma = 1.
"""

from __future__ import annotations

import numpy as np


def _check(w: np.ndarray, gamma: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or w.size == 0 or np.isnan(w).any():
        raise ValueError("need a non-empty 1-d array of terminal wealth without NaN")
    if gamma <= 0:
        raise ValueError("CRRA needs gamma > 0")
    if gamma < 1 and (w < 0).any():
        raise ValueError("U is undefined for W < 0 when gamma < 1")
    return w


def certainty_equivalent(w: np.ndarray, gamma: float) -> float:
    w = _check(w, gamma)
    if gamma >= 1 and (w <= 0).any():
        return 0.0  # Lemma 1
    if gamma == 1:
        return float(np.exp(np.log(w).mean()))
    x = (1 - gamma) * np.log(np.maximum(w, np.finfo(float).tiny))
    lse = x.max() + np.log(np.exp(x - x.max()).sum())
    return float(np.exp((lse - np.log(w.size)) / (1 - gamma)))


def ce_standard_error(w: np.ndarray, gamma: float) -> float:
    """Delta-method MC standard error of `certainty_equivalent`; NaN when CE = 0 by Lemma 1."""
    w = _check(w, gamma)
    if gamma >= 1 and (w <= 0).any():
        return float("nan")
    ce = certainty_equivalent(w, gamma)
    if gamma == 1:
        return float(ce * np.log(w).std(ddof=1) / np.sqrt(w.size))
    x = (1 - gamma) * np.log(np.maximum(w, np.finfo(float).tiny))
    z = np.exp(x - x.max())  # proportional to W^{1-gamma}; the ratio sd/mean is unchanged
    return float(abs(ce) / abs(1 - gamma) * z.std(ddof=1) / (z.mean() * np.sqrt(w.size)))


def _gradient_terms(w: np.ndarray, gamma: float) -> np.ndarray:
    """Per-path term g_m with CE_hat - CE ~ mean_m g_m - E g (delta method, evaluation.md §6.1)."""
    ce = certainty_equivalent(w, gamma)
    if gamma == 1:
        return np.asarray(ce * np.log(w), dtype=float)
    x = (1 - gamma) * np.log(np.maximum(w, np.finfo(float).tiny))
    z = np.exp(x - x.max())  # z / mean z = u_m / u_bar exactly, without overflow
    return np.asarray(ce * (z / z.mean()) / (1 - gamma), dtype=float)


def ce_diff_standard_error(wa: np.ndarray, wb: np.ndarray, gamma: float) -> float:
    """Delta-method MC s.e. of CE(wa) - CE(wb) on common paths (wa[m], wb[m] share path m).

    NaN when either CE is 0 by Lemma 1. With wb constant it equals ce_standard_error(wa).
    """
    wa, wb = _check(wa, gamma), _check(wb, gamma)
    if wa.shape != wb.shape:
        raise ValueError("paired wealth arrays must have the same paths")
    if gamma >= 1 and ((wa <= 0).any() or (wb <= 0).any()):
        return float("nan")
    d = _gradient_terms(wa, gamma) - _gradient_terms(wb, gamma)
    return float(d.std(ddof=1) / np.sqrt(wa.size))
