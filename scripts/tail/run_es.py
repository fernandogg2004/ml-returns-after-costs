"""Tail risk Part A on real data: ES backtests of the Phase 4 forecasts (tail_risk.md A1-A4).

Sample 𝒪: origins 2000-01 .. 2023-08 (T = 284), forecast for month t+1. Forecasts are recomputed
with the Phase 4 code (scripts/phase4/run_risk.py: GARCH-N / GARCH-t on 10 years of daily USD
data, refit each January, D-G3 monthly aggregation; t uses that year's daily nu, 8.0 in a fallback
year, exactly as the Phase 4 VaR did). Zero conditional mean (A0, inherited).
- Market (USD): A-S Z2 (decision rule, Holm over the 2 models) and Z1 (descriptive), M = 100,000.
- FZ0 comparison GARCH-N vs GARCH-t: DM, Newey-West lag floor(4 (T/100)^(2/9)) (descriptive).
- 49 industries: Z2/Z1 p-values (M = 20,000) and FZ0 differences, descriptive only.
Rows are appended to experiments/log.csv before anything is printed.

Run:  python scripts/tail/run_es.py [--synthetic]     (--synthetic: smoke test, not logged)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from project.evaluation.inference import hac_mean_test, holm, nw_lag
from project.risk.es_backtest import es_backtest, es_normal, es_t, fz0_loss, var_t_level
from project.risk.volatility import trailing_demeaned

spec = importlib.util.spec_from_file_location("run_risk", "scripts/phase4/run_risk.py")
assert spec is not None and spec.loader is not None
P4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P4)

OUT, LOG = Path("experiments/tail"), Path("experiments/log.csv")
ALPHA = 0.025


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def provenance() -> dict[str, str]:
    dirty = [
        ln
        for ln in git("status", "--porcelain").splitlines()
        if "experiments/tail/" not in ln and "experiments/log.csv" not in ln  # run outputs
    ]
    return {
        "git_hash": git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(
            Path("config/data_snapshot.yaml").read_bytes()
        ).hexdigest()[:16],
    }


def forecasts(eps: pd.Series, origins: pd.PeriodIndex, ndays: pd.Series
              ) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:  # fmt: skip
    """{"N": (h, None), "t": (h, nu per origin)} as in the Phase 4 VaR backtest."""
    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for dist, key in (("normal", "N"), ("t", "t")):
        h, _, nus = P4.garch_forecasts(eps, origins, ndays, dist)
        nu = None if key == "N" else np.array([nus.get(t.year, 8.0) for t in origins])
        out[key] = (h.to_numpy(dtype=float), nu)
    return out


def var_es(h: np.ndarray, nu: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if nu is None:
        return stats.norm.ppf(1 - ALPHA) * np.sqrt(h), es_normal(h, ALPHA)
    return var_t_level(h, ALPHA, nu), es_t(h, ALPHA, nu)


def assess(x: np.ndarray, fc: dict[str, tuple[np.ndarray, np.ndarray | None]], draws: int,
           seed: int) -> dict[str, Any]:  # fmt: skip
    ok = np.isfinite(x) & np.isfinite(fc["N"][0]) & np.isfinite(fc["t"][0])
    res: dict[str, Any] = {"T": int(ok.sum())}
    loss = {}
    for key, (h, nu) in fc.items():
        nu_ok = None if nu is None else nu[ok]
        bt = es_backtest(x[ok], h[ok], ALPHA, nu_ok, draws=draws, seed=seed)
        res[key] = bt.__dict__
        v, e = var_es(h[ok], nu_ok)
        loss[key] = fz0_loss(-v, -e, x[ok], ALPHA)
    d = loss["N"] - loss["t"]
    mean, se, t, p = hac_mean_test(d, lag=nw_lag(len(d)))
    res["fz0"] = {"mean_N": float(loss["N"].mean()), "mean_t": float(loss["t"].mean()),
                  "diff_N_minus_t": mean, "se": se, "t": t, "p": p,
                  "lag": nw_lag(len(d))}  # fmt: skip
    return res


def main(synthetic: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    usd, _ = P4.load_daily(synthetic)
    o_start, o_end = ("2000-01", "2003-11") if synthetic else ("2000-01", "2023-08")
    origins = pd.period_range(o_start, o_end, freq="M")
    eps = trailing_demeaned(usd)
    ndays = eps.notna().groupby(pd.DatetimeIndex(eps.index).to_period("M")).size()
    m_ret = P4.monthly(usd)

    def x_of(a: str) -> np.ndarray:
        return np.asarray(m_ret[a].reindex(origins + 1).to_numpy(dtype=float))

    draws_mkt, draws_ind = (2000, 500) if synthetic else (100_000, 20_000)

    mkt = assess(x_of("_MKT"), forecasts(eps["_MKT"], origins, ndays), draws_mkt, seed=7)
    adj = holm([mkt["N"]["p_z2"], mkt["t"]["p_z2"]])
    for key, a in zip(("N", "t"), adj, strict=True):
        mkt[key]["p_z2_holm"] = a
        mkt[key]["reject_5pct"] = bool(a < 0.05)

    ind_rows = []
    for k, a in enumerate(c for c in usd.columns if c != "_MKT"):
        r = assess(x_of(a), forecasts(eps[a], origins, ndays), draws_ind, seed=100 + k)
        ind_rows.append({"industry": a, "T": r["T"],
                         **{f"{q}_{key}": r[key][q] for key in ("N", "t")
                            for q in ("hits", "z2", "p_z2", "z1", "p_z1")},
                         "fz0_diff": r["fz0"]["diff_N_minus_t"],
                         "fz0_t": r["fz0"]["t"]})  # fmt: skip
    ind = pd.DataFrame(ind_rows)
    ind_summ = {
        key: {
            "reject_z2_5pct": int((ind[f"p_z2_{key}"] < 0.05).sum()),
            "median_p_z2": float(ind[f"p_z2_{key}"].median()),
            "median_hits": float(ind[f"hits_{key}"].median()),
        }
        for key in ("N", "t")
    }
    ind_summ["fz0"] = {"t_prefers": int((ind["fz0_diff"] > 0).sum()), "n": len(ind)}  # fmt: skip

    if not synthetic:  # log before printing
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with LOG.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            base = [stamp, prov["git_hash"], prov["config_hash"], prov["data_snapshot_hash"],
                    "T", "", "diagnostic", "O"]  # fmt: skip
            for key, model in (("N", "GARCH-N"), ("t", "GARCH-t")):
                b = mkt[key]
                w.writerow([uuid.uuid4().hex[:12], *base, model, "", "market ES 97.5%",
                            "z2|p_z2|p_z2_holm|z1|p_z1|hits",
                            "|".join(f"{b[q]:.6g}" for q in ("z2", "p_z2", "p_z2_holm", "z1",
                                                              "p_z1", "hits")),
                            2, "tail_risk.md A2; zero mean; M=100000"])  # fmt: skip
            fz = mkt["fz0"]
            w.writerow([uuid.uuid4().hex[:12], *base, "GARCH-N vs GARCH-t", "", "market FZ0",
                        "diff|se|t|p", "|".join(f"{fz[q]:.6g}" for q in ("diff_N_minus_t", "se",
                                                                         "t", "p")),
                        1, "tail_risk.md A3; descriptive"])  # fmt: skip
    sfx = "_synthetic" if synthetic else ""
    meta = {"provenance": prov, "alpha": ALPHA, "market": mkt, "industries": ind_summ}
    (OUT / f"es_backtest{sfx}.json").write_text(json.dumps(meta, indent=1, default=str))
    ind.to_csv(OUT / f"es_industries{sfx}.csv", index=False)
    if not synthetic:
        print(json.dumps(meta, indent=1, default=str))
    else:
        print("synthetic smoke run finished; outputs written with suffix _synthetic")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    main(ap.parse_args().synthetic)
