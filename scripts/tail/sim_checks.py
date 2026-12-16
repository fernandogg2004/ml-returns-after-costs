"""Tail-risk validation on simulated data (tail_risk.md §4: V3 and V6). No real data is read.

V3  Size and power of the A-S Z1/Z2 tests at T = 284, alpha = 2.5%, with the forecast h known.
    Null distributions are simulated once per forecast model (M draws); R replicates per case.
V6  Size of the whole Phase 4 procedure under estimation error: daily GARCH(1,1)-t data (market-
    like parameters), 21 trading days a month, refit each January on the previous 10 years, monthly
    forecast by D-G3, ES from the daily nu (approximation A1), A-S p-values conditional on the
    fitted model. The daily model is correct; the monthly t_nu shape and the parameter error are
    the approximations being measured.

Run:  python scripts/tail/sim_checks.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from project.risk import garch as G
from project.risk.es_backtest import (
    es_backtest,
    es_normal,
    es_t,
    simulate_returns,
    var_t_level,
    z_stats,
)

OUT = Path("experiments/tail")
ALPHA, T = 0.025, 284
DAILY = {"omega": 1.5e-6, "alpha": 0.09, "beta": 0.90, "nu": 7.75}  # nu: Phase 4 median
DAYS = 21


def _forecast(h: np.ndarray, nu: float | None) -> tuple[np.ndarray, np.ndarray]:
    if nu is None:
        return stats.norm.ppf(1 - ALPHA) * np.sqrt(h), es_normal(h, ALPHA)
    return var_t_level(h, ALPHA, nu), es_t(h, ALPHA, nu)


def v3(reps: int, m: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.001, 0.006, T)  # monthly variances, 3%-8% vol
    t3 = np.sqrt(h) * rng.standard_t(3, (reps, T)) / math.sqrt(3.0)
    cases = {  # name: (forecast nu, data)
        "size: normal forecast, normal data": (None, simulate_returns(h, None, reps, rng)),
        "size: t5 forecast, t5 data": (5.0, simulate_returns(h, 5.0, reps, rng)),
        "power: normal forecast, variance-matched t3 data": (None, t3),
        "power: normal forecast, true variance 1.5h": (
            None, simulate_returns(1.5 * h, None, reps, rng)),
        "power: normal forecast, true variance 2h": (
            None, simulate_returns(2.0 * h, None, reps, rng)),
    }  # fmt: skip
    rows = []
    for name, (nu, x) in cases.items():
        var, es = _forecast(h, nu)
        n1, n2, nn = z_stats(simulate_returns(h, nu, m, rng), var, es, ALPHA)
        n1 = np.sort(n1[nn > 0])
        n2 = np.sort(n2)
        z1, z2, n = z_stats(x, var, es, ALPHA)
        p2 = np.searchsorted(n2, z2, side="right") / len(n2)
        p1 = np.where(n > 0, np.searchsorted(n1, np.nan_to_num(z1), side="right") / len(n1), np.nan)
        rows.append({"check": "V3", "case": name, "reps": reps,
                     "reject_z2_5pct": float(np.mean(p2 < 0.05)),
                     "reject_z1_5pct": float(np.nanmean(p1 < 0.05)),
                     "mean_hits": float(n.mean())})  # fmt: skip
    return pd.DataFrame(rows)


def _v6_rep(seed: int, draws: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    years_fit, years_test = 10, math.ceil(T / 12)
    n_days = DAYS * 12 * (years_fit + years_test)
    eps = G.simulate(n_days, DAILY["omega"], DAILY["alpha"], DAILY["beta"], rng, nu=DAILY["nu"])
    month = np.arange(n_days) // DAYS
    x_m = np.bincount(month, weights=eps)  # monthly return = sum of daily returns
    out: dict[str, float] = {"seed": seed}
    for dist, key in [("normal", "N"), ("t", "t")]:
        h = np.full(T, np.nan)
        nu_t = np.full(T, np.nan)
        for y in range(years_test):
            lo, hi = DAYS * 12 * y, DAYS * 12 * (y + years_fit)
            fit = G.fit_garch(eps[lo:hi], dist=dist, se=False)
            if not fit.converged or not fit.persistence < 1:
                continue
            # s2[j] = sigma^2 of relative day j given days < j (filter_sigma2's convention)
            s2 = G.filter_sigma2(eps[lo : hi + DAYS * 12], fit.omega, fit.alpha, fit.beta)
            for k in range(12):
                i = 12 * y + k  # target month 12*(y + years_fit) + k; origin = the month before
                if i >= T:
                    break
                first = hi - lo + DAYS * k  # first day of the target month, relative to lo
                h[i] = G.monthly_forecast(fit, float(s2[first]), DAYS)
                nu_t[i] = fit.nu
        ok = np.isfinite(h)
        x = x_m[12 * years_fit : 12 * years_fit + T][ok]
        nu = None if dist == "normal" else nu_t[ok]
        bt = es_backtest(x, h[ok], ALPHA, nu, draws=draws, seed=seed + 1)
        out.update({f"p_z2_{key}": bt.p_z2, f"p_z1_{key}": bt.p_z1, f"hits_{key}": bt.hits,
                    f"T_{key}": int(ok.sum())})  # fmt: skip
    return out


def main(quick: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reps3, m3 = (500, 5000) if quick else (5000, 100_000)
    reps6, draws6 = (8, 1000) if quick else (400, 5000)
    tab3 = v3(reps3, m3, seed=11)
    print(tab3.to_string(index=False))
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as ex:
        rows = list(ex.map(_v6_rep, range(1000, 1000 + reps6), [draws6] * reps6))
    v6 = pd.DataFrame(rows)

    def se(p: float) -> float:
        return math.sqrt(p * (1 - p) / len(v6))

    summ = []
    for key in ("N", "t"):
        for z in ("z2", "z1"):
            r = float(np.nanmean(v6[f"p_{z}_{key}"] < 0.05))
            summ.append({"check": "V6", "case": f"GARCH-{key} pipeline, {z}", "reps": len(v6),
                         f"reject_{z}_5pct": r, "mc_se": se(r),
                         "mean_hits": float(v6[f"hits_{key}"].mean())})  # fmt: skip
    tab6 = pd.DataFrame(summ)
    print(tab6.to_string(index=False))
    sfx = "_quick" if quick else ""
    pd.concat([tab3, tab6]).to_csv(OUT / f"sim_checks{sfx}.csv", index=False)
    v6.to_csv(OUT / f"sim_v6_reps{sfx}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
