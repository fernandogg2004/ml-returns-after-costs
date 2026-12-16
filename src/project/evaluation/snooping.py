"""Data-snooping tests: White's Reality Check, Hansen's SPA, Romano-Wolf stepM
(docs/math/data_snooping.md §1).

d is a (T, K) array of performance differentials against the benchmark: d[t, k] > 0 means
candidate k beat the benchmark in period t. H0: max_k E[d_k] <= 0.

All three procedures use ONE set of stationary-bootstrap month indices (Politis & Romano 1994),
shared by every candidate, so the dependence across candidates is kept (§1.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from project.evaluation.blocklength import block_length
from project.evaluation.bootstrap import stationary_indices


@dataclass(frozen=True)
class SpaResult:
    t_rc: float  # max_k sqrt(T) dbar_k
    t_spa: float  # max(max_k sqrt(T) dbar_k / omega_k, 0)
    p_rc: float
    p_spa_l: float
    p_spa_c: float
    p_spa_u: float
    mean_block: float
    dbar: np.ndarray  # (K,)
    omega: np.ndarray  # (K,) bootstrap s.d. of sqrt(T) dbar_k


def common_block(d: np.ndarray) -> float:
    """One mean block length for all candidates: the median of the per-column Politis-White
    values (§1.3; Hansen 2005 uses a single length)."""
    return float(np.median([block_length(d[:, k]) for k in range(d.shape[1])]))


def boot_means(d: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(B, K) bootstrap means: row b averages d over the months idx[b] (same rows for all k)."""
    out: np.ndarray = d[idx].mean(axis=1)
    return out


def spa_test(d: np.ndarray, idx: np.ndarray, mean_block: float = float("nan")) -> SpaResult:
    """RC and SPA_{l,c,u} p-values from shared bootstrap indices idx of shape (B, T).

    Hansen (2005, §2): Z*_kb = dbar*_kb - dbar_k + mu_k, with mu^l = min(dbar, 0),
    mu^c = dbar 1{sqrt(T) dbar/omega <= -sqrt(2 log log T)}, mu^u = 0; RC is the
    non-studentized statistic with mu^u (White 2000). p = share of draws with T* >= T: when every
    t_k < 0, T_SPA = 0 and most recentred T* are exactly 0, so a strict '>' would reject for
    negative performance. For T > 0 ties have probability 0 and the two agree."""
    t, _ = d.shape
    rt = math.sqrt(t)
    dbar = d.mean(axis=0)
    centred = rt * (boot_means(d, idx) - dbar)  # (B, K): sqrt(T)(dbar* - dbar)
    omega = centred.std(axis=0, ddof=0)
    if np.any(omega <= 0):
        raise ValueError("a candidate has zero bootstrap variance")
    tstat = rt * dbar / omega
    t_rc = float(np.max(rt * dbar))
    t_spa = float(max(np.max(tstat), 0.0))
    p_rc = float(np.mean(centred.max(axis=1) >= t_rc))
    thr = -math.sqrt(2.0 * math.log(math.log(t)))
    mus = {"l": np.minimum(dbar, 0.0), "c": dbar * (tstat <= thr), "u": np.zeros_like(dbar)}
    p = {}
    for name, mu in mus.items():
        stat = np.maximum(((centred + rt * mu) / omega).max(axis=1), 0.0)
        p[name] = float(np.mean(stat >= t_spa))  # >=: T = 0 ties with T* = 0 (no rejection)
    return SpaResult(t_rc, t_spa, p_rc, p["l"], p["c"], p["u"], mean_block, dbar, omega)


def stepm(d: np.ndarray, idx: np.ndarray, alpha: float = 0.05) -> list[int]:
    """Romano & Wolf (2005) studentized stepM: indices k with E[d_k] > 0 at FWER alpha.

    Each step: c = (1 - alpha) quantile over draws of max_{k active} sqrt(T)(dbar*_k - dbar_k)/
    omega_k; reject every active k with sqrt(T) dbar_k / omega_k > c; stop when none is rejected."""
    t = d.shape[0]
    dbar = d.mean(axis=0)
    centred = math.sqrt(t) * (boot_means(d, idx) - dbar)
    omega = centred.std(axis=0, ddof=0)
    tstat = math.sqrt(t) * dbar / omega
    z = centred / omega
    active = list(range(d.shape[1]))
    rejected: list[int] = []
    while active:
        crit = float(np.quantile(z[:, active].max(axis=1), 1.0 - alpha))
        new = [k for k in active if tstat[k] > crit]
        if not new:
            break
        rejected += new
        active = [k for k in active if k not in new]
    return sorted(rejected)


def run(
    d: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = 0.05
) -> tuple[SpaResult, list[int]]:
    """Block length from the data, one set of indices, then SPA/RC and stepM on it."""
    b = common_block(d)
    idx = stationary_indices(d.shape[0], b, n_boot, rng)
    return spa_test(d, idx, b), stepm(d, idx, alpha)


@dataclass(frozen=True)
class NullModel:
    """Gaussian VAR(1) with diagonal AR coefficients, fitted to the dependence of base series
    (data_snooping.md §9, option 1). Means are never used: simulated panels have mean 0."""

    phi: np.ndarray  # (M,) lag-1 autocorrelations
    sd: np.ndarray  # (M,) standard deviations of the series
    chol: np.ndarray  # (M, M) Cholesky factor of the residual correlation


def fit_null(x: np.ndarray) -> NullModel:
    """phi_k = lag-1 autocorrelation; R = correlation of e_k = x_k,t - phi_k x_k,t-1 (centred)."""
    xc = x - x.mean(axis=0)
    phi = np.array([np.corrcoef(xc[1:, k], xc[:-1, k])[0, 1] for k in range(x.shape[1])])
    e = xc[1:] - phi * xc[:-1]
    r = np.corrcoef(e, rowvar=False)
    r = np.atleast_2d(r) + 1e-10 * np.eye(x.shape[1])
    return NullModel(phi, xc.std(axis=0), np.linalg.cholesky(r))


def simulate_null(m: NullModel, t: int, rng: np.random.Generator, burn: int = 100) -> np.ndarray:
    """(t, M) stationary draw with corr(x_t, x_t-1) = phi, sd and innovation correlation of m."""
    k = len(m.phi)
    e = rng.standard_normal((t + burn, k)) @ m.chol.T * np.sqrt(1.0 - m.phi**2)
    x = np.empty_like(e)
    x[0] = rng.standard_normal(k) @ m.chol.T
    for s in range(1, t + burn):
        x[s] = m.phi * x[s - 1] + e[s]
    out: np.ndarray = x[burn:] * m.sd
    return out
