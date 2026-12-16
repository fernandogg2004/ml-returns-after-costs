"""Phase 5 (b): precompute the common target w* (policies.md §1; deviation D-007).

For every forecast origin t = 2000-01 .. 2023-08 (the Phase 3 OOS forecasts; holdout untouched),
gamma in {1 (Kelly benchmark), 2, 5, 10} and model in {M5 LightGBM, M0 zero}:
    w*_t = argmax_simplex mu_t'w - gamma/2 w' Sigma_t w,
Sigma_t = Ledoit-Wolf on the 60 months ending at t: EUR from origin 2003-12, USD before (D-007).
Output: experiments/phase5/targets.parquet (origin, model, gamma, sigma, industry, w, gap) and
experiments/phase5/targets.yaml (provenance and summary).

The option A check that led to D-007 ran once at commit a2376cf (experiments/phase5/option_a.yaml,
logged as calibration); it is not repeated here. Precomputing targets is not an evaluation, so no
row is added to experiments/log.csv.

Run:  python scripts/phase5/precompute_targets.py
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from project.data.holdout import guard_daily, read_holdout
from project.policies.target import EUR_FIRST, aligned, policy_covariance, target_weights
from project.risk.covariance import rolling_ledoit_wolf

SNAP = Path("config/data_snapshot.yaml")
OUT = Path("experiments/phase5")
MODELS = {"M5": "M5_lgbm", "M0": "M0_zero"}
GAMMAS = (1.0, 2.0, 5.0, 10.0)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def monthly(r: pd.DataFrame) -> pd.DataFrame:
    per = pd.DatetimeIndex(r.index).to_period("M")
    return (1 + r).groupby(per).prod(min_count=1) - 1


def compute_targets(fc: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """w*_t for every origin t in ``fc`` (month as Period), every gamma and model.

    df: long daily returns (date, asset, r_usd, r_eur), already passed through the guard.
    Rows: origin, model, gamma, sigma ('USD'|'EUR'), gap, industry, w.
    """
    inds = sorted(fc["industry"].unique())
    last = fc["month"].max()
    wide = {
        c: df.pivot_table(index="date", columns="asset", values=c)[inds] for c in ("r_usd", "r_eur")
    }
    cov_usd = rolling_ledoit_wolf(monthly(wide["r_usd"]).loc[:last], window=60)
    cov_eur = rolling_ledoit_wolf(monthly(wide["r_eur"]).loc[:last].dropna(how="all"), window=60)
    if min(cov_eur) != EUR_FIRST:  # D-007 assumes the first 60-month EUR window ends 2003-12
        raise SystemExit(f"first EUR window ends {min(cov_eur)}, expected {EUR_FIRST}")
    rows = []
    for key, grp in fc.groupby("month"):
        t = pd.Period(str(key), "M")  # typed key (groupby keys are Hashable)
        src, assets, est = policy_covariance(t, cov_usd, cov_eur)
        for name, col in MODELS.items():
            mu, sig = aligned(grp.set_index("industry")[col].sort_index(), assets, est.sigma)
            for g in GAMMAS:
                res = target_weights(mu, sig, g)
                base = {"origin": str(t), "model": name, "gamma": g, "sigma": src, "gap": res.gap}
                rows += [
                    base | {"industry": i, "w": float(w)} for i, w in zip(inds, res.x, strict=True)
                ]
    return pd.DataFrame(rows)


def main() -> None:
    dirty = "-dirty" if _git("status", "--porcelain") else ""
    prov = {
        "git_hash": _git("rev-parse", "HEAD") + dirty,
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16],
    }
    fc = pd.read_parquet("experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    df = guard_daily(
        pd.read_parquet("data/processed/daily_eur.parquet").set_index("date"), read_holdout(SNAP)
    ).reset_index()
    out = compute_targets(fc, df)
    last = fc["month"].max()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "targets.parquet", index=False)
    per = out.groupby(["origin", "model", "gamma"])
    summary = {
        "provenance": prov,
        "origins": f"{fc['month'].min()}..{last}",
        "qps": int(per.ngroups),
        "max_fw_gap": float(out["gap"].max()),
        "origins_usd": int(out.loc[out["sigma"] == "USD", "origin"].nunique()),
        "origins_eur": int(out.loc[out["sigma"] == "EUR", "origin"].nunique()),
    }
    text = yaml.safe_dump(summary, sort_keys=False)
    (OUT / "targets.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
