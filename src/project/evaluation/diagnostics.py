"""Inner Monte Carlo variance from paired repeats (docs/math/coverage_diagnosis.md, D2).

If theta1_k and theta2_k are two estimates of the same quantity theta_k from independent inner
draws (same outer replicate k, fresh inner seeds), then E[(theta1_k - theta2_k)^2] = 2 v_M(k),
whatever theta_k is. Averaging over k gives an unbiased estimate of the mean inner variance,
with no delta method and no assumption on the shape of the estimator's distribution.
"""

from __future__ import annotations

import numpy as np


def paired_mc_variance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """v_hat = mean_k (first_k - second_k)^2 / 2 along axis 0 (replicates); keeps other axes."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.shape[0] < 2:
        raise ValueError("need two arrays of equal shape with at least 2 replicates")
    out: np.ndarray = 0.5 * np.mean((a - b) ** 2, axis=0)
    return out
