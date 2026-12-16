"""Phase 4 analysis: volatility-model comparison, covariance diagnostics, market VaR backtests.

All descriptive / exploratory (preregistration §6: the core volatility comparison is
descriptive; H3 waits for an amendment). Risk inputs are USD (risk_models.md §1, option A).

Origins t = 2000-01 .. 2023-08 (the Phase 2-3 sample O); each forecast is for month t+1.
- Volatility (per industry): EWMA(0.94), GARCH-N and GARCH-t (10-year daily window, refit
  each January on data through December of the previous year; EWMA fallback, counted),
  monthly HAR-RV. Target: realized variance RV_{t+1}. Losses QLIKE and MSE, averaged across
  industries each month; pairwise two-sided DM; MCS on QLIKE.
- Covariance: Ledoit-Wolf on 60 monthly USD returns; conditioning per month; realized variance of
  the GMV portfolio from LW vs the sample covariance; USD-vs-EUR GMV weight distance 2004+.
- VaR: USD market return (spec §5 amended at implementation: a 10-year EUR GARCH window does not
  exist before 2009, and option A puts all risk models in USD), 95% and 99%, normal (GARCH-N)
  and t (GARCH-t); Kupiec exact + asymptotic, Christoffersen.
Monthly returns are compounded from French daily returns (holdout-guarded file).

Run:  python scripts/phase4/run_risk.py [--synthetic]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from project.data.holdout import guard_daily, read_holdout
from project.evaluation.forecast_tests import model_confidence_set
from project.evaluation.inference import hac_mean_test
from project.risk import garch as G
from project.risk.backtest import christoffersen, kupiec, var_normal, var_t
from project.risk.covariance import gmv_weights, ledoit_wolf, rolling_ledoit_wolf
from project.risk.volatility import (
    ewma_month_end,
    har_forecasts,
    realized_variance,
    trailing_demeaned,
)

OUT, LOG = Path("experiments/phase4"), Path("experiments/log.csv")
FIELDS = ["run_id", "timestamp_utc", "git_hash", "config_hash", "data_snapshot_hash", "phase",
          "hypothesis", "purpose", "sample_block", "model", "policy", "scenario", "metric_name",
          "metric_value", "n_configs_in_family", "notes"]  # fmt: skip


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def provenance() -> dict[str, str]:
    return {
        "git_hash": _git("rev-parse", "HEAD") + ("-dirty" if _git("status", "--porcelain") else ""),
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(
            Path("config/data_snapshot.yaml").read_bytes()
        ).hexdigest()[:16],
    }


def log_rows(rows: list[dict[str, str]], prov: dict[str, str], dry: bool) -> None:
    if dry:
        return
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        for r in rows:
            w.writerow(
                {
                    "run_id": uuid.uuid4().hex[:12],
                    "timestamp_utc": stamp,
                    "phase": "4",
                    "purpose": "descriptive",
                    **prov,
                    **r,
                }
            )


def load_daily(synthetic: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide daily USD and EUR returns (columns: 49 industries + _MKT), holdout-guarded."""
    if synthetic:
        rng = np.random.default_rng(0)
        days = pd.bdate_range("1985-01-01", "2003-12-31")
        cols = [f"I{k:02d}" for k in range(8)] + ["_MKT"]
        usd = pd.DataFrame(
            {c: G.simulate(len(days), 2e-6, 0.08, 0.90, rng) for c in cols}, index=days
        )
        fx = pd.Series(G.simulate(len(days), 5e-7, 0.05, 0.93, rng), index=days)
        eur = (1 + usd).mul(1 + fx, axis=0) - 1
        eur.loc[eur.index < pd.Timestamp("1999-01-05")] = np.nan
        return usd, eur
    df = pd.read_parquet("data/processed/daily_eur.parquet").set_index("date")
    df = guard_daily(df, read_holdout(Path("config/data_snapshot.yaml")))
    return (df.pivot_table(index=df.index, columns="asset", values="r_usd"),
            df.pivot_table(index=df.index, columns="asset", values="r_eur"))  # fmt: skip


def monthly(r: pd.DataFrame) -> pd.DataFrame:
    per = pd.DatetimeIndex(r.index).to_period("M")
    return (1 + r).groupby(per).prod(min_count=1) - 1


def garch_forecasts(eps: pd.Series, origins: pd.PeriodIndex, ndays: pd.Series, dist: str
                    ) -> tuple[pd.Series, int, dict[int, float]]:  # fmt: skip
    """h_{t+1|t} per origin; params refit each January on 10 years through Dec of year-1."""
    x = eps.dropna()
    out = pd.Series(np.nan, index=origins)
    fallbacks, nus = 0, {}
    for y in sorted(set(origins.year)):
        lo, hi = pd.Timestamp(f"{y - 10}-01-01"), pd.Timestamp(f"{y - 1}-12-31")
        fit = G.fit_garch(x[(x.index >= lo) & (x.index <= hi)].to_numpy(), dist=dist, se=False)
        win = x[(x.index >= lo) & (x.index <= pd.Timestamp(f"{y}-12-31"))]
        months_y = origins[origins.year == y]
        if not fit.converged or not fit.persistence < 1:
            fallbacks += 1
            ew = ewma_month_end(x[x.index <= pd.Timestamp(f"{y}-12-31")])
            for t in months_y:
                out[t] = ndays.get(t + 1, np.nan) * ew.get(t, np.nan)
            continue
        nus[y] = fit.nu
        s2 = pd.Series(
            G.filter_sigma2(win.to_numpy(), fit.omega, fit.alpha, fit.beta)[1:], index=win.index
        )
        s2_end = s2.groupby(pd.DatetimeIndex(s2.index).to_period("M")).last()
        for t in months_y:
            if t in s2_end.index and (t + 1) in ndays.index:
                out[t] = G.monthly_forecast(fit, float(s2_end[t]), int(ndays[t + 1]))
    return out, fallbacks, nus


def main(synthetic: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    sfx = "_synthetic" if synthetic else ""
    usd, eur = load_daily(synthetic)
    o_start, o_end = (pd.Period("2000-01", "M"), pd.Period("2003-11", "M")) if synthetic else \
        (pd.Period("2000-01", "M"), pd.Period("2023-08", "M"))  # fmt: skip
    origins = pd.period_range(o_start, o_end, freq="M")
    eps = trailing_demeaned(usd)
    rv = realized_variance(eps)
    ndays = eps.notna().groupby(pd.DatetimeIndex(eps.index).to_period("M")).size()
    assets = [c for c in usd.columns if c != "_MKT"]

    # ---- Volatility models -------------------------------------------------------------
    fc: dict[str, pd.DataFrame] = {m: pd.DataFrame(index=origins, columns=assets, dtype=float)
                                   for m in ["EWMA", "GARCH-N", "GARCH-t", "HAR"]}  # fmt: skip
    fallback_n = {"GARCH-N": 0, "GARCH-t": 0}
    nu_all: list[float] = []
    for a in assets:
        ew = ewma_month_end(eps[a])
        fc["EWMA"][a] = [ndays.get(t + 1, np.nan) * ew.get(t, np.nan) for t in origins]
        for m, dist in [("GARCH-N", "normal"), ("GARCH-t", "t")]:
            f, fb, nus = garch_forecasts(eps[a], origins, ndays, dist)
            fc[m][a], fallback_n[m] = f.to_numpy(), fallback_n[m] + fb
            nu_all += list(nus.values()) if dist == "t" else []
        har, _ = har_forecasts(rv[a].loc[rv[a].first_valid_index() :])  # consecutive months
        fc["HAR"][a] = har.reindex(origins).to_numpy()
    target = pd.DataFrame({a: rv[a].reindex(origins + 1).to_numpy() for a in assets}, index=origins)
    losses = {}
    for m, h in fc.items():
        ok = (h > 0) & (target > 0)
        q = (target / h - np.log(target / h) - 1).where(ok)
        e = ((target - h) ** 2).where(ok)
        losses[m] = pd.DataFrame({"qlike": q.mean(axis=1), "mse": e.mean(axis=1)})
    summary = pd.DataFrame(
        {m: {"qlike": d["qlike"].mean(), "mse": d["mse"].mean()} for m, d in losses.items()}
    ).T
    models = list(fc)
    dm = {}
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            for loss in ["qlike", "mse"]:
                d = (losses[a][loss] - losses[b][loss]).dropna().to_numpy()
                mean, _se, t, p = hac_mean_test(d)
                dm[f"{a}-{b}:{loss}"] = {"mean_diff": mean, "t": t, "p_two_sided": p}
    dm_df = pd.DataFrame(dm).T
    mcs = model_confidence_set(pd.DataFrame({m: losses[m]["qlike"] for m in models}).dropna())

    # ---- Covariance ----------------------------------------------------------------------
    m_usd = monthly(usd[assets])
    cov = rolling_ledoit_wolf(m_usd.loc[:o_end], window=60)
    cond_rows, gmv_lw, gmv_s = [], [], []
    for t in origins:
        if t not in cov or (t + 1) not in m_usd.index:
            continue
        names, est = cov[t]
        cond_rows.append(
            {"month": str(t), "delta": est.delta, "kappa": est.condition, "eig_min": est.eig_min}
        )
        block = m_usd.loc[t - 59 : t, names].to_numpy()
        xc = block - block.mean(0)
        r_next = m_usd.loc[t + 1, names].to_numpy()
        gmv_lw.append(float(gmv_weights(est.sigma) @ r_next))
        try:
            gmv_s.append(float(gmv_weights(xc.T @ xc / len(xc)) @ r_next))
        except np.linalg.LinAlgError:
            gmv_s.append(math.nan)
    cond = pd.DataFrame(cond_rows)
    gmv = {"realized_var_lw": float(np.var(gmv_lw)), "realized_var_sample": float(np.nanvar(gmv_s)),
           "months": len(gmv_lw)}  # fmt: skip
    m_eur = monthly(eur[assets])
    l1 = []
    for t in origins:
        blk_e, blk_u = m_eur.loc[t - 59 : t], m_usd.loc[t - 59 : t]
        if len(blk_e) < 60 or blk_e.isna().any().any():
            continue
        w_usd = gmv_weights(ledoit_wolf(blk_u.to_numpy()).sigma)
        w_eur = gmv_weights(ledoit_wolf(blk_e.to_numpy()).sigma)
        l1.append(float(np.abs(w_usd - w_eur).sum()))
    usd_eur = {"months": len(l1), "mean_l1": float(np.mean(l1)) if l1 else math.nan,
               "max_l1": float(np.max(l1)) if l1 else math.nan}  # fmt: skip

    # ---- Market VaR (USD) ----------------------------------------------------------------
    mkt_eps = eps["_MKT"]
    r_mkt = monthly(usd[["_MKT"]])["_MKT"].reindex(origins + 1).to_numpy()
    var_rows = {}
    for dist, label in [("normal", "N"), ("t", "t")]:
        h, _, nus = garch_forecasts(mkt_eps, origins, ndays, dist)
        for p in (0.05, 0.01):
            if dist == "normal":
                v = var_normal(h.to_numpy(), p)
            else:
                nu_by_origin = np.array([nus.get(t.year, 8.0) for t in origins])
                v = np.array(
                    [
                        var_t(np.array([hh]), p, nu)[0]
                        for hh, nu in zip(h.to_numpy(), nu_by_origin, strict=True)
                    ]
                )
            ok = ~np.isnan(v) & ~np.isnan(r_mkt)
            hits = (r_mkt[ok] < -v[ok]).astype(int)
            var_rows[f"{label}_{int((1 - p) * 100)}"] = {
                **kupiec(hits, p),
                **christoffersen(hits, p),
            }
    var_df = pd.DataFrame(var_rows).T

    # ---- Save, log, print ---------------------------------------------------------------
    for name, df in [
        ("vol_losses", summary),
        ("vol_dm", dm_df),
        ("vol_mcs", mcs.to_frame()),
        ("cov_condition", cond),
        ("var_backtest", var_df),
        ("cov_gmv", pd.Series(gmv).to_frame("value")),
        ("cov_usd_vs_eur", pd.Series(usd_eur).to_frame("value")),
    ]:
        df.to_csv(OUT / f"{name}{sfx}.csv")
    diag = {
        "garch_fallbacks": fallback_n,
        "t_nu_median": float(np.median(nu_all)) if nu_all else math.nan,
    }
    rows = [
        {
            "hypothesis": "phase4-vol",
            "sample_block": "O",
            "model": k,
            "metric_name": "t|p_two_sided",
            "metric_value": f"{r.t:.4f}|{r.p_two_sided:.6f}",
            "n_configs_in_family": str(len(dm_df)),
            "notes": "descriptive DM",
        }
        for k, r in dm_df.iterrows()
    ]
    rows += [
        {
            "hypothesis": "phase4-var",
            "sample_block": "O",
            "model": k,
            "metric_name": "hits|p_exact|p_cc",
            "metric_value": f"{int(r.hits)}|{r.p_exact:.6f}|{r.p_cc}",
            "n_configs_in_family": str(len(var_df)),
            "notes": "USD market",
        }
        for k, r in var_df.iterrows()
    ]
    log_rows(rows, prov, synthetic)
    cols = ["hits", "rate", "p_exact", "p_asym", "p_ind", "p_cc"]
    print(f"provenance {prov}")
    print(diag)
    print(summary)
    print("MCS", mcs.round(3).to_dict())
    delta_med, kappa_med = cond["delta"].median(), cond["kappa"].median()
    print(f"LW delta median {delta_med:.3f}, kappa median {kappa_med:.1f}")
    print("GMV", gmv)
    print("USD vs EUR", usd_eur)
    print(var_df[cols])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--synthetic", action="store_true", help="dry run on synthetic data; no logging"
    )
    main(ap.parse_args().synthetic)
