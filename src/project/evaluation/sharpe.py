"""Probabilistic and deflated Sharpe ratios (docs/math/diagnostics.md §6).

On a monthly active-return series d_1..d_T (no annualization), with SR = mean / sd, sample
skewness g3 and raw (non-excess) kurtosis g4:
  PSR(SR*) = Phi( (SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) )
             Bailey & Lopez de Prado (2012), J. of Risk 15(2); variance of SR from Mertens
             (2002), which assumes i.i.d. returns.
  SR0      = sqrt(V) [ (1 - g_E) Phi^{-1}(1 - 1/N) + g_E Phi^{-1}(1 - 1/(N e)) ]
             the approximate expected maximum of N independent trial SRs with variance V
             (Bailey & Lopez de Prado 2014, J. of Portfolio Management 40(5)); g_E = Euler's
             constant. DSR = PSR(SR0).
  Lo (2002), FAJ 58(4): with autocorrelations rho_k, the 12-month SR is eta SR, with
             eta = 12 / sqrt(12 + 2 sum_{k=1}^{11} (12 - k) rho_k)   (sqrt(12) if i.i.d.).
Trial count (§6, decision 3): distinct (policy with parameters, scenario) pairs among the
Phase 6 `calibration` and `reported` rows of experiments/log.csv, P0 excluded (benchmark).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe_stats(d: np.ndarray) -> dict[str, float]:
    """Monthly SR, skewness, raw kurtosis and T of a 1-d series."""
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or d.size < 3 or d.std(ddof=1) == 0:
        raise ValueError("need a non-constant 1-d series of length >= 3")
    return {"sr": float(d.mean() / d.std(ddof=1)), "skew": float(skew(d)),
            "kurt": float(kurtosis(d, fisher=False)), "t": float(d.size)}  # fmt: skip


def psr(sr: float, sr_star: float, t: float, g3: float, g4: float) -> float:
    var = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if var <= 0:
        raise ValueError("non-positive variance term: moments inconsistent with this SR")
    return float(norm.cdf((sr - sr_star) * np.sqrt(t - 1.0) / np.sqrt(var)))


def expected_max_sr(n_trials: int, v: float) -> float:
    """SR0 of BLdP (2014); 0 for a single trial (nothing to deflate)."""
    if n_trials < 1 or v < 0:
        raise ValueError("need N >= 1 and V >= 0")
    if n_trials == 1:
        return 0.0
    z = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
    z += EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(v) * z)


def dsr(sr: float, t: float, g3: float, g4: float, n_trials: int, v: float) -> float:
    return psr(sr, expected_max_sr(n_trials, v), t, g3, g4)


def lo_eta(rho: np.ndarray) -> float:
    """Lo's 12-month factor from autocorrelations rho_1..rho_11; NaN if the variance is <= 0."""
    rho = np.asarray(rho, dtype=float)
    if rho.shape != (11,):
        raise ValueError("need the 11 autocorrelations at lags 1..11")
    denom = 12 + 2 * float(np.sum((12 - np.arange(1, 12)) * rho))
    return float(12 / np.sqrt(denom)) if denom > 0 else float("nan")


def lo_annual_sr(d: np.ndarray) -> float:
    """Lo (2002) 12-month SR from monthly returns, with sample autocorrelations at lags 1-11."""
    d = np.asarray(d, dtype=float)
    x = d - d.mean()
    rho = np.array([x[k:] @ x[:-k] / (x @ x) for k in range(1, 12)])
    return lo_eta(rho) * sharpe_stats(d)["sr"]


def count_trials(log: pd.DataFrame) -> int:
    """Decision 3's N from the experiment log (rows logged before inspection, rule 7)."""
    rows = log[(log["phase"].astype(str) == "6") & log["purpose"].isin(["calibration", "reported"])]
    rows = rows[rows["policy"].astype(str).str.split("(").str[0] != "P0"]
    return len(rows[["policy", "scenario"]].drop_duplicates())
