"""H3 V2: do the deep models recover the conditional variance on simulated panels?

(h3_deep_volatility.md §5.) Three data-generating processes for a 49-series daily panel:
  garch_n  GARCH(1,1), omega 2e-6, alpha 0.08, beta 0.90, Gaussian
  garch_t  the same with unit-variance t_6 innovations
  harch    sigma2_d = w + a1 r2_{d-1} + a5 mean(r2_{d-5..d-1}) + a22 mean(r2_{d-22..d-1}),
           (a1, a5, a22) = (0.15, 0.35, 0.45), w = 5e-6 (HARCH, Mueller et al. 1997);
           GARCH(1,1) is misspecified here.
The oracle is the true E_t[sum of next-month squared returns] (closed form for GARCH, the
linear expectation recursion for HARCH). Labels in the N years before 1995 train the models
(N = 2, 5, 10; validation = the last 1, 1, 2 of them); every model forecasts 1995-1999.
Reported: mean QLIKE in excess of the oracle for LSTM, TCN and GARCH-N QMLE fitted on the
same N years. Acceptance: the deep excess falls with N and is below eps = 0.0157 at N = 10.
Synthetic data only; nothing is logged to experiments/log.csv.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project.risk import deep_run as R
from project.risk import garch as G
from project.risk.deep_data import build, month_ends, month_sizes, qlike
from project.risk.volatility import realized_variance, trailing_demeaned

OUT = Path("experiments/h3")
DAYS = pd.bdate_range("1983-01-03", "1999-12-31")
TEST0, TEST_YEARS, K = 1995, 5, 49
SIZES = {2: (1, 1), 5: (4, 1), 10: (8, 2)}  # N -> (train_years, valid_years)
OMEGA, ALPHA, BETA = 2e-6, 0.08, 0.90
HARCH = (5e-6, 0.15, 0.35, 0.45)


def garch_panel(rng: np.random.Generator, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """(returns, sigma2_next) arrays of shape (days, K); sigma2_next[d] = sigma2_{d+1}."""
    r = np.column_stack([G.simulate(len(DAYS), OMEGA, ALPHA, BETA, rng, nu) for _ in range(K)])
    s2 = np.column_stack([G.filter_sigma2(r[:, j], OMEGA, ALPHA, BETA)[1:] for j in range(K)])
    return r, s2


def harch_panel(rng: np.random.Generator, burn: int = 500) -> np.ndarray:
    w, a1, a5, a22 = HARCH
    n = len(DAYS) + burn
    r2 = np.full((n, K), w / (1 - a1 - a5 - a22))
    r = np.zeros((n, K))
    for d in range(22, n):
        s2 = w + a1 * r2[d - 1] + a5 * r2[d - 5 : d].mean(0) + a22 * r2[d - 22 : d].mean(0)
        r[d] = np.sqrt(s2) * rng.standard_normal(K)
        r2[d] = r[d] ** 2
    return r[burn:]


def harch_oracle(r: np.ndarray, end: int, n_days: int) -> np.ndarray:
    """sum_{k=1..n} E[r2_{end+k}] given r up to day ``end`` (expectation recursion)."""
    w, a1, a5, a22 = HARCH
    x = list(r[end - 21 : end + 1] ** 2)  # last 22 squared returns, oldest first
    total = np.zeros(K)
    for _ in range(n_days):
        s = w + a1 * x[-1] + a5 * np.mean(x[-5:], 0) + a22 * np.mean(x[-22:], 0)
        total += s
        x.append(s)
    return total


def oracle_frame(dgp: str, r: np.ndarray, s2_next: np.ndarray | None) -> pd.DataFrame:
    """Oracle h for every (origin month, series) from 1984-01 on."""
    idx = pd.DatetimeIndex(DAYS)
    ends, sizes = month_ends(idx), month_sizes(idx)
    rows = {}
    fit = G.GarchFit(OMEGA, ALPHA, BETA, math.inf, math.nan, True, np.full(3, np.nan))
    for t, e in ends.items():
        if (t + 1) not in sizes or t.year < 1984:
            continue
        n = sizes[t + 1]
        if s2_next is not None:
            rows[t] = [G.monthly_forecast(fit, float(s2_next[e, j]), n) for j in range(K)]
        else:
            rows[t] = list(harch_oracle(r, e, n))
    cols = [f"S{j:02d}" for j in range(K)]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols)


def garch_benchmark(r: pd.DataFrame, n_years: int, origins: list[pd.Period]) -> pd.DataFrame:
    """GARCH-N QMLE fitted on the N years before TEST0, filtered through the test period."""
    ends, sizes = month_ends(pd.DatetimeIndex(r.index)), month_sizes(pd.DatetimeIndex(r.index))
    lo = pd.Timestamp(f"{TEST0 - n_years}-01-01")
    out = {}
    for c in r.columns:
        x = r[c].to_numpy()
        win = (r.index >= lo) & (r.index < pd.Timestamp(f"{TEST0}-01-01"))
        fit = G.fit_garch(x[win], dist="normal", se=False)
        start = int(np.argmax(win))
        s2 = G.filter_sigma2(x[start:], fit.omega, fit.alpha, fit.beta)[1:]
        out[c] = [G.monthly_forecast(fit, float(s2[ends[t] - start]), sizes[t + 1])
                  for t in origins]  # fmt: skip
    return pd.DataFrame(out, index=origins)


def main(workers: int, quick: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, dgp in enumerate(["garch_n", "garch_t", "harch"]):
        rng = np.random.default_rng(100 + k)
        if dgp == "harch":
            arr, s2n = harch_panel(rng), None
        else:
            arr, s2n = garch_panel(rng, math.inf if dgp == "garch_n" else 6.0)
        cols = [f"S{j:02d}" for j in range(K)]
        r = pd.DataFrame(arr, index=DAYS, columns=cols)
        eps = trailing_demeaned(r)
        rv = realized_variance(eps)
        orc = oracle_frame(dgp, arr, s2n)
        s = build(eps, rv, pd.period_range("1984-01", "1999-11", freq="M"))
        for n_years, (ty, vy) in SIZES.items():
            res = {}
            for kind in ("lstm", "tcn"):
                t0 = time.time()
                kw: dict[str, Any] = (
                    {"hidden": (16,), "seeds": (0, 1), "max_epochs": 30} if quick else {}
                )
                yr = R.run_year(
                    kind,
                    s,
                    TEST0,
                    workers,
                    train_years=ty,
                    valid_years=vy,
                    test_years=TEST_YEARS,
                    **kw,
                )
                res[kind] = (yr, round(time.time() - t0))
            te = res["lstm"][0].test
            h_or = np.array([orc.at[o, i] for o, i in zip(te.origin, te.industry, strict=True)])
            origins = sorted(set(te.origin))
            gb = garch_benchmark(r, n_years, origins)
            h_g = np.array([gb.at[o, i] for o, i in zip(te.origin, te.industry, strict=True)])
            ok = np.isfinite(te.rv_next) & (te.rv_next > 0)
            base = qlike(te.rv_next[ok], h_or[ok]).mean()
            row = {"dgp": dgp, "n_years": n_years, "oracle_qlike": base,
                   "garch_n_excess": qlike(te.rv_next[ok], h_g[ok]).mean() - base}  # fmt: skip
            for kind, (yr, secs) in res.items():
                row[f"{kind}_excess"] = qlike(te.rv_next[ok], yr.h[ok]).mean() - base
                row[f"{kind}_hidden"], row[f"{kind}_seconds"] = yr.hidden, secs
            rows.append(row)
            print({a: (round(b, 5) if isinstance(b, float) else b) for a, b in row.items()},
                  flush=True)  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / ("sim_recovery_quick.csv" if quick else "sim_recovery.csv"),
                              index=False)  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="1 H, 2 seeds, 30 epochs (smoke test)")
    a = ap.parse_args()
    main(a.workers, a.quick)
