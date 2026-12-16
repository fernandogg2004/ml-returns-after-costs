"""H3 on real data: deep (LSTM, TCN) vs GARCH-N monthly industry variance forecasts.

(h3_deep_volatility.md §2, §4, §6; pre-registration amendment A-1.)
  --block dev  test years 1980-1999: engineering only (V7); descriptive table.
  --block O    test years 2000-2023, origins 2000-01 .. 2023-08 (the Phase 4 sample 𝒪):
               the registered H3 tests. Rows are appended to experiments/log.csv BEFORE
               anything is printed.
Benchmarks (EWMA, GARCH-N, GARCH-t, HAR) are recomputed with the Phase 4 code, unchanged.
Common sample: (origin, industry) pairs where every model has a positive forecast and RV > 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from project.evaluation.forecast_tests import model_confidence_set
from project.evaluation.inference import hac_mean_test, holm, nw_lag, tost
from project.risk import deep_run as R
from project.risk.deep_data import build, qlike, qlike_excess
from project.risk.volatility import (
    ewma_month_end,
    har_forecasts,
    realized_variance,
    trailing_demeaned,
)

OUT, LOG = Path("experiments/h3"), Path("experiments/log.csv")
EPS = qlike_excess(0.2)  # registered margin 0.0157
BLOCKS = {"dev": (range(1980, 2000), "1979-12", "1999-11"),
          "O": (range(2000, 2024), "2000-01", "2023-08")}  # fmt: skip
spec = importlib.util.spec_from_file_location("run_risk", "scripts/phase4/run_risk.py")
assert spec is not None and spec.loader is not None
P4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P4)


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def provenance() -> dict[str, str]:
    return {
        "git_hash": git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else ""),
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(
            Path("config/data_snapshot.yaml").read_bytes()
        ).hexdigest()[:16],
    }


def benchmarks(
    eps: pd.DataFrame, rv: pd.DataFrame, origins: pd.PeriodIndex
) -> dict[str, pd.DataFrame]:
    ndays = eps.notna().groupby(pd.DatetimeIndex(eps.index).to_period("M")).size()
    fc = {m: pd.DataFrame(index=origins, columns=eps.columns, dtype=float)
          for m in ["EWMA", "GARCH-N", "GARCH-t", "HAR"]}  # fmt: skip
    for a in eps.columns:
        ew = ewma_month_end(eps[a])
        fc["EWMA"][a] = [ndays.get(t + 1, np.nan) * ew.get(t, np.nan) for t in origins]
        for m, dist in [("GARCH-N", "normal"), ("GARCH-t", "t")]:
            fc[m][a] = P4.garch_forecasts(eps[a], origins, ndays, dist)[0].to_numpy()
        har, _ = har_forecasts(rv[a].loc[rv[a].first_valid_index() :])  # as in Phase 4
        fc["HAR"][a] = har.reindex(origins).to_numpy()
    return fc


def long(fc: pd.DataFrame, name: str) -> pd.Series:
    s = pd.Series(fc.stack(future_stack=True))
    s.index = pd.MultiIndex.from_arrays(
        [s.index.get_level_values(0).astype(str), s.index.get_level_values(1)],
        names=["origin", "industry"],
    )
    return s.rename(name)


def size_at(phi: float, t: int, eps: float, sd: float, reps: int = 2000) -> tuple[float, float]:
    """Monte Carlo size of DM (mean 0) and TOST (mean eps) for AR(1) noise with coefficient phi."""
    rng = np.random.default_rng(20261214)
    e = rng.standard_normal((reps, t + 50))
    x = np.zeros_like(e)
    for k in range(1, t + 50):
        x[:, k] = phi * x[:, k - 1] + e[:, k]
    z = x[:, 50:] * sd * math.sqrt(1 - phi**2)
    dm = np.mean([hac_mean_test(row)[3] < 0.05 for row in z])
    to = np.mean([tost(eps + row, eps)["p"] < 0.05 for row in z])
    return float(dm), float(to)


def main(block: str, workers: int, quick: bool = False) -> None:
    if quick and block != "dev":
        raise SystemExit("--quick is a smoke test of the dev block only")
    OUT.mkdir(parents=True, exist_ok=True)
    prov, t_start = provenance(), time.time()
    years, o0, o1 = BLOCKS[block]
    kw: dict[str, Any] = {"hidden": (16,), "seeds": (0,), "max_epochs": 3} if quick else {}
    if quick:
        years, o0, o1 = range(1980, 1982), "1979-12", "1981-11"
    tag = block + ("_quick" if quick else "")
    usd, _ = P4.load_daily(False)
    ind = [c for c in usd.columns if c != "_MKT"]
    eps = trailing_demeaned(usd[ind])
    rv = realized_variance(eps)
    s = build(eps, rv, pd.period_range(eps.index[0].to_period("M"), o1, freq="M"))
    origins = pd.period_range(o0, o1, freq="M")
    deep, chosen = {}, {}
    for kind in ("lstm", "tcn"):
        res = [R.run_year(kind, s, y, workers, **kw) for y in years]
        df = R.as_frame(res)
        deep[kind.upper()] = df.set_index(["origin", "industry"])["h"]
        chosen[kind] = {r.year: {"H": r.hidden, "val": r.val_qlike, "epochs": r.best_epochs}
                        for r in res}  # fmt: skip
    fc = benchmarks(eps, rv, origins)
    target = pd.DataFrame({a: rv[a].reindex(origins + 1).to_numpy() for a in ind}, index=origins)
    tab = pd.concat([long(target, "rv")] + [long(v, k) for k, v in fc.items()]
                    + [v.rename(k) for k, v in deep.items()], axis=1)  # fmt: skip
    tab = tab[tab.index.get_level_values("origin").isin(origins.astype(str))]
    models = ["EWMA", "GARCH-N", "GARCH-t", "HAR", "LSTM", "TCN"]
    ok = (tab["rv"] > 0) & (tab[models] > 0).all(axis=1)
    tab_ok = tab[ok]
    loss = pd.DataFrame({m: qlike(tab_ok["rv"].to_numpy(), tab_ok[m].to_numpy()) for m in models},
                        index=tab_ok.index)  # fmt: skip
    monthly = loss.groupby(level="origin").mean()
    mse = ((tab_ok[models].sub(tab_ok["rv"], axis=0)) ** 2).groupby(level="origin").mean()
    tab.to_parquet(OUT / f"forecasts_{tag}.parquet")
    summary = pd.DataFrame({"qlike": monthly.mean(), "mse": mse.mean()})
    rows: list[dict[str, Any]] = []
    tests: dict[str, dict[str, Any]] = {}
    for m in ["LSTM", "TCN"]:
        d = (monthly[m] - monthly["GARCH-N"]).to_numpy()
        mean, se, stat, p_dm = hac_mean_test(d)
        tt = tost(d, EPS, fixed_b=True)
        ar1 = float(np.corrcoef(d[1:], d[:-1])[0, 1])
        tests[m] = {"delta": mean, "se": se, "t": stat, "p_dm": p_dm, "p_tost": tt["p"],
                    "lo90": tt["lo90"], "hi90": tt["hi90"], "eq_fixed_b": tt["equivalent_fixed_b"],
                    "ar1": ar1, "T": len(d), "lag": nw_lag(len(d))}  # fmt: skip
    for key, col in (("p_dm_holm", "p_dm"), ("p_tost_holm", "p_tost")):
        adj = holm([tests[m][col] for m in ("LSTM", "TCN")])
        for m, a in zip(("LSTM", "TCN"), adj, strict=True):
            tests[m][key] = a
    for m, r in tests.items():
        dm_rej, eq = r["p_dm_holm"] < 0.05, r["p_tost_holm"] < 0.05
        r["verdict"] = (("better" if r["delta"] < 0 else "worse") + (" (within eps)" if eq else "")
                        if dm_rej else ("equivalent" if eq else "inconclusive"))  # fmt: skip
        r["size_dm"], r["size_tost"] = size_at(
            r["ar1"], r["T"], EPS, float(np.std(monthly[m] - monthly["GARCH-N"]))
        )
        rows.append({"model": m, "metric_name": "delta|se|p_dm|p_dm_holm|p_tost|p_tost_holm",
                     "metric_value": "|".join(f"{r[k]:.6g}" for k in ("delta", "se", "p_dm",
                     "p_dm_holm", "p_tost", "p_tost_holm")), "notes": r["verdict"]})  # fmt: skip
    mcs = model_confidence_set(monthly[models])
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with (
        LOG.open("a", newline="", encoding="utf-8")
        if not quick
        else open(OUT / "log_quick.csv", "w", newline="", encoding="utf-8") as f
    ):
        w = csv.writer(f)
        for r in rows:
            w.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                        prov["data_snapshot_hash"], "H3", "H3",
                        "confirmatory" if block == "O" else "development", block, r["model"], "",
                        "vs GARCH-N", r["metric_name"], r["metric_value"], 2,
                        f"QLIKE, eps={EPS:.4f}, Holm; {r['notes']}"])  # fmt: skip
    meta = {"block": block, "provenance": prov, "torch": torch.__version__,
            "python": platform.python_version(), "cpu": platform.processor(),
            "workers": workers, "seconds": round(time.time() - t_start), "eps": EPS,
            "n_pairs": int(ok.sum()), "n_pairs_all": len(tab), "chosen": chosen}  # fmt: skip
    (OUT / f"run_{tag}.json").write_text(json.dumps(meta, indent=1, default=str))
    summary.to_csv(OUT / f"losses_{tag}.csv")
    pd.DataFrame(tests).T.to_csv(OUT / f"tests_{tag}.csv")
    pd.Series(mcs, name="mcs_p").to_csv(OUT / f"mcs_{tag}.csv")
    print(summary.round(5).to_string(), "\n", pd.DataFrame(tests).T.to_string(), "\n", mcs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["dev", "O"], required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="dev smoke test, not logged")
    a = ap.parse_args()
    main(a.block, a.workers, a.quick)
