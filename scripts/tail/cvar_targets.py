"""Tail risk Part B (a): the CVaR target w^C per origin and the lambda rule (tail_risk.md B1-B2).

For each origin t = 2000-01 .. 2023-08: scenarios = the 60 monthly returns t-59 .. t of the 49
industries in the currency of Sigma_t (EUR from 2003-12, USD before: D-007, policy_covariance),
mu_t = the M5 forecast, beta = 0.90, w_ref = the mean-variance target w*_t(gamma = 5).
lambda rule (B2, decision 4): on the K origins (2000-01 .. 2011-11, the origins of K's months),
pick lambda in {0.25, 0.5, 1, 2, 4, 8} whose median ex-ante volatility sqrt(w^C' Sigma_t w^C) is
closest to the median of sqrt(w*' Sigma_t w*). Ex-ante quantities only; no realized outcome.
Output: experiments/tail/targets_cvar.parquet (schema of targets.parquet; model M5, gamma 5.0 as
the key the harness reads) and experiments/tail/cvar_targets.yaml. One "calibration" log row.

Run:  python scripts/tail/cvar_targets.py
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from project.data.holdout import guard_daily, read_holdout
from project.policies.cvar import cvar_target
from project.policies.target import aligned, policy_covariance
from project.risk.covariance import rolling_ledoit_wolf

SNAP, OUT = Path("config/data_snapshot.yaml"), Path("experiments/tail")
BETA, GAMMA, WINDOW = 0.90, 5.0, 60
GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
K_LAST_ORIGIN = pd.Period("2011-11", "M")


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def monthly(r: pd.DataFrame) -> pd.DataFrame:
    per = pd.DatetimeIndex(r.index).to_period("M")
    return (1 + r).groupby(per).prod(min_count=1) - 1


def main() -> None:
    dirty = [
        ln
        for ln in git("status", "--porcelain").splitlines()
        if "experiments/tail/" not in ln and "experiments/log.csv" not in ln  # run outputs
    ]
    prov = {"git_hash": git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    fc = pd.read_parquet("experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    tg = pd.read_parquet("experiments/phase5/targets.parquet")
    tg = tg[(tg["model"] == "M5") & (tg["gamma"] == GAMMA)]
    df = guard_daily(pd.read_parquet("data/processed/daily_eur.parquet").set_index("date"),
                     read_holdout(SNAP)).reset_index()  # fmt: skip
    inds = sorted(fc["industry"].unique())
    wide = {c: df.pivot_table(index="date", columns="asset", values=c)[inds]
            for c in ("r_usd", "r_eur")}  # fmt: skip
    mon = {"USD": monthly(wide["r_usd"]), "EUR": monthly(wide["r_eur"]).dropna(how="all")}
    last = fc["month"].max()
    cov = {"USD": rolling_ledoit_wolf(mon["USD"].loc[:last], window=WINDOW),
           "EUR": rolling_ledoit_wolf(mon["EUR"].loc[:last], window=WINDOW)}  # fmt: skip

    prob = {}  # origin -> (mu, scenarios, sigma, w_ref, src), all in `inds` order
    for key, grp in fc.groupby("month"):
        t = pd.Period(str(key), "M")
        src, assets, est = policy_covariance(t, cov["USD"], cov["EUR"])
        mu, sig = aligned(grp.set_index("industry")["M5_lgbm"].sort_index(), assets, est.sigma)
        sc = mon[src].loc[t - WINDOW + 1 : t, inds]
        if len(sc) != WINDOW or sc.isna().any().any():
            raise SystemExit(f"incomplete {src} scenario window at {t}")
        w_ref = tg[tg["origin"] == str(t)].set_index("industry")["w"].reindex(inds).to_numpy()
        prob[t] = (mu, sc.to_numpy(), sig, w_ref, src)

    def vol(w: np.ndarray, s: np.ndarray) -> float:
        return float(np.sqrt(w @ s @ w))

    k_orig = [t for t in prob if t <= K_LAST_ORIGIN]
    mv_med = float(np.median([vol(prob[t][3], prob[t][2]) for t in k_orig]))
    table = {}
    for lam in GRID:
        v = [vol(cvar_target(p[0], p[1], BETA, lam, p[3]).w, p[2])
             for p in (prob[t] for t in k_orig)]  # fmt: skip
        table[lam] = float(np.median(v))
    lam_star = min(GRID, key=lambda g: (abs(table[g] - mv_med), g))

    rows, diag = [], []
    for t, (mu_t, sc_t, sig_t, wr, src_t) in prob.items():
        res = cvar_target(mu_t, sc_t, BETA, lam_star, wr)
        rows += [{"origin": str(t), "model": "M5", "gamma": GAMMA, "sigma": src_t, "gap": 0.0,
                  "industry": i, "w": float(w)}
                 for i, w in zip(inds, res.w, strict=True)]  # fmt: skip
        diag.append({"origin": str(t), "l1_vs_mv": float(np.abs(res.w - wr).sum()),
                     "vol_cvar": vol(res.w, sig_t), "vol_mv": vol(wr, sig_t),
                     "n_hold_cvar": int((res.w > 1e-4).sum()),
                     "n_hold_mv": int((wr > 1e-4).sum())})  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"],
            prov["config_hash"], prov["data_snapshot_hash"], "T", "", "calibration",
            "K origins 2000-01..2011-11 (ex-ante only)", "M5", "CVaR target", "beta=0.90",
            "lambda_star|median_vol_mv|median_vol_cvar", f"{lam_star:g}|{mv_med:.6g}|"
            f"{table[lam_star]:.6g}", len(GRID), "tail_risk.md B2 risk-matching rule"])  # fmt: skip
    pd.DataFrame(rows).to_parquet(OUT / "targets_cvar.parquet", index=False)
    d = pd.DataFrame(diag)
    d.to_csv(OUT / "cvar_targets_diag.csv", index=False)
    summ = {"provenance": prov, "beta": BETA, "gamma_ref": GAMMA, "lambda_grid": list(GRID),
            "median_vol_mv_K": mv_med, "median_vol_cvar_K": table, "lambda_star": lam_star,
            "origins": f"{min(prob)}..{max(prob)}", "share_l1_gt_0.10": float(
                (d["l1_vs_mv"] > 0.10).mean()), "median_l1": float(d["l1_vs_mv"].median()),
            "median_holdings": {"cvar": float(d["n_hold_cvar"].median()),
                                "mv": float(d["n_hold_mv"].median())}}  # fmt: skip
    text = yaml.safe_dump(summ, sort_keys=False)
    (OUT / "cvar_targets.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
