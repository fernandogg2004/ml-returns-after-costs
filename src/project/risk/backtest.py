"""VaR forecasts and backtests (risk_models.md §5; derivations D-V).

VaR at level p (e.g. p = 0.01 for 99% VaR) from a zero-mean variance forecast h:
  normal: VaR = -z_p sqrt(h);   unit-variance t_nu: VaR = -t_nu^{-1}(p) sqrt((nu-2)/nu) sqrt(h).
Hit I_t = 1{r_t < -VaR_t}.
- Kupiec POF: LR_uc = -2[ln L(p) - ln L(pi_hat)], pi_hat = x/T. p-values: asymptotic chi2_1 and
  EXACT: P_{H0}(LR(X) >= LR(x_obs)) with X ~ Binomial(T, p). Decisions use the exact p-value
  (at T = 284, p = 1% the chi2 test has actual size 8.4%; derivations, numerical checks).
- Christoffersen: first-order Markov chain on hits; LR_ind ~ chi2_1,
  LR_cc = LR_uc + LR_ind ~ chi2_2.
  0 ln 0 := 0; if a transition probability cannot be estimated, LR_ind and LR_cc are NaN.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def var_normal(h: np.ndarray, p: float) -> np.ndarray:
    return np.asarray(-stats.norm.ppf(p) * np.sqrt(h), dtype=float)


def var_t(h: np.ndarray, p: float, nu: float) -> np.ndarray:
    return np.asarray(-stats.t.ppf(p, nu) * math.sqrt((nu - 2) / nu) * np.sqrt(h), dtype=float)


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


def _lr_uc(x: int, t: int, p: float) -> float:
    pi = x / t
    return -2.0 * (_xlogy(t - x, 1 - p) + _xlogy(x, p) - _xlogy(t - x, 1 - pi) - _xlogy(x, pi))


def kupiec(hits: np.ndarray, p: float) -> dict[str, float]:
    h = np.asarray(hits, dtype=int)
    t, x = len(h), int(h.sum())
    lr = _lr_uc(x, t, p)
    lr_all = np.array([_lr_uc(k, t, p) for k in range(t + 1)])
    pmf = stats.binom.pmf(np.arange(t + 1), t, p)
    p_exact = float(pmf[lr_all >= lr - 1e-12].sum())
    return {"T": t, "hits": x, "rate": x / t, "lr_uc": lr,
            "p_asym": float(stats.chi2.sf(lr, 1)), "p_exact": min(p_exact, 1.0)}  # fmt: skip


def christoffersen(hits: np.ndarray, p: float) -> dict[str, float]:
    h = np.asarray(hits, dtype=int)
    prev, nxt = h[:-1], h[1:]
    n00 = int(((prev == 0) & (nxt == 0)).sum())
    n01 = int(((prev == 0) & (nxt == 1)).sum())
    n10 = int(((prev == 1) & (nxt == 0)).sum())
    n11 = int(((prev == 1) & (nxt == 1)).sum())
    out: dict[str, float] = {"n00": n00, "n01": n01, "n10": n10, "n11": n11}
    if n00 + n01 == 0 or n10 + n11 == 0:  # a transition probability is not estimable
        out.update(lr_ind=math.nan, p_ind=math.nan, lr_cc=math.nan, p_cc=math.nan)
        return out
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_restricted = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_markov = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
                 + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))  # fmt: skip
    lr_ind = -2.0 * (ll_restricted - ll_markov)
    lr_cc = _lr_uc(int(h.sum()), len(h), p) + lr_ind
    out.update(lr_ind=lr_ind, p_ind=float(stats.chi2.sf(lr_ind, 1)),
               lr_cc=lr_cc, p_cc=float(stats.chi2.sf(lr_cc, 2)))  # fmt: skip
    return out
