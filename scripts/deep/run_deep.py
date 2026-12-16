"""Deep return forecasts on real data: NN_star and CA_star (deep_forecasting.md §4, §5).

  --block dev  test years 1990-1999: engineering only; ridge refitted here for comparison.
  --block O    test years 2000-2023 (origins 2000-01 .. 2023-08), run ONCE on frozen code:
               tests T1 and T2. Rows go to experiments/log.csv BEFORE anything is printed.
Each finished year is stored in data/interim/deep/<block>/ with the hash of the model code, so
an interrupted run resumes; a file made by other code is refused, never reused.
M0-M5 on O are the stored Phase 3 forecasts. All forecasts are demeaned by month (Lemma 1).

Run:  python scripts/deep/run_deep.py --block dev|O [--workers 10] [--years 1990 1991]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from project.data.panel import load_panel
from project.evaluation.forecast_tests import diebold_mariano, model_confidence_set, monthly_loss
from project.evaluation.inference import (
    fixed_b_critical_value,
    hac_mean_test,
    holm,
    ic_series,
    nw_lag,
)
from project.models import adapters as A
from project.models import deep_year as Y
from project.models.walkforward import check_split, make_split, rows, walk_forward

OUT, TMP, LOG = Path("experiments/deep"), Path("data/interim/deep"), Path("experiments/log.csv")
YEARS = {"dev": list(range(1990, 2000)), "O": list(range(2000, 2024))}
STAR = ["NN_star", "CA_star"]
CODE = [Path(f"src/project/models/{f}.py") for f in ("deep_data", "deep_nets", "deep_year")]


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def digest(paths: list[Path]) -> str:
    text = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in paths)
    return hashlib.sha256(text).hexdigest()[:16]


def forecasts(panel: pd.DataFrame, block: str, years: list[int], workers: int,
              ) -> tuple[pd.DataFrame, dict[int, Any]]:  # fmt: skip
    folder, code = TMP / block, digest(CODE)
    folder.mkdir(parents=True, exist_ok=True)
    parts, recs = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for y in years:
            s, f = make_split(y), folder / f"{y}.pkl"
            check_split(s)
            if not f.exists():
                t0 = time.time()
                fc, rec = Y.run_year(*(rows(panel, b) for b in (s.train, s.val, s.test)),
                                     map_fn=pool.map)  # fmt: skip
                pd.to_pickle({"code": code, "fc": fc, "rec": rec}, f)
                print(f"{y} done in {time.time() - t0:.0f} s", flush=True)
            got = pd.read_pickle(f)
            if got["code"] != code:
                raise SystemExit(f"{f} was made by other model code; delete it to recompute")
            parts.append(got["fc"])
            recs[y] = got["rec"]
    return pd.concat(parts), recs


def ic(fc: pd.DataFrame, m: str) -> pd.Series:
    """Monthly rank IC; 0 where the forecast is constant (data_snooping.md §9 convention)."""
    flat = fc[m].groupby(level="month").std() < 1e-12
    with np.errstate(invalid="ignore"):
        return ic_series(fc, m, A.TARGET).where(~flat, 0.0)


def main(block: str, workers: int, only: list[int] | None) -> None:
    years = only or YEARS[block]
    if block == "O" and (only or git("status", "--porcelain", "--", ".", ":(exclude)experiments")):
        raise SystemExit("the run on O needs every year and a clean tree")
    prov = {"git_hash": git("rev-parse", "HEAD"), "config_hash": digest([Path(__file__), *CODE]),
            "data_snapshot_hash": hashlib.sha256(Path("config/data_snapshot.yaml").read_bytes()
                                                 ).hexdigest()[:16]}  # fmt: skip
    panel = load_panel()  # holdout-guarded
    deep, recs = forecasts(panel, block, years, workers)
    if only:
        return
    if block == "O":
        base = pd.read_parquet("experiments/phase3/forecasts.parquet")
        base["month"] = pd.PeriodIndex(base["month"], freq="M")
        base = base.set_index(["month", "industry"]).drop(columns=A.TARGET)
    else:
        base = pd.DataFrame({"M0_zero": 0.0, "M3_ridge": walk_forward(panel, years, A.ridge)[0]})
    fc = deep.join(base).assign(**{A.TARGET: panel.loc[deep.index, A.TARGET]})
    fc = fc.dropna(subset=[A.TARGET])
    if fc.isna().any().any():
        raise SystemExit("a model has no forecast for some labelled row")
    y, models = fc[A.TARGET], [c for c in fc.columns if c != A.TARGET]
    fc[models] = fc[models] - fc[models].groupby(level="month").transform("mean")
    t = fc.index.get_level_values("month").nunique()
    cv1 = fixed_b_critical_value((nw_lag(t) + 1) / t, alpha=0.10)  # one-sided 5%
    loss = pd.DataFrame({m: monthly_loss(y, fc[m]) for m in models})
    scale = loss["M0_zero"].mean()  # turns a loss difference into R2_oos units

    t1, t2 = {}, {}
    for m in [c for c in models if c not in ("M0_zero", "CA_recon")]:
        mean, se, stat, _ = hac_mean_test(ic(fc, m).to_numpy())
        t1[m] = {"mean_ic": mean, "se": se, "t": stat, "lo90": mean - 1.645 * se,
                 "hi90": mean + 1.645 * se, "p1": 0.5 * math.erfc(stat / math.sqrt(2)),
                 "fixed_b_reject": bool(stat > cv1)}  # fmt: skip
        if m != "M3_ridge":
            d = diebold_mariano(y, fc["M3_ridge"], fc[m])  # > 0: m has the lower loss
            t2[m] = {"dm_mean": d["mean"], "t": d["t"], "p1": d["p_one_sided"],
                     "r2_gain": d["mean"] / scale, "lo90": (d["mean"] - 1.645 * d["se"]) / scale,
                     "hi90": (d["mean"] + 1.645 * d["se"]) / scale}  # fmt: skip
    for tab in (t1, t2):
        for m, p in zip(STAR, holm([tab[m]["p1"] for m in STAR]), strict=True):
            tab[m]["p_holm"] = p
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    purpose = "exploratory" if block == "O" else "development"
    head = [prov["git_hash"], prov["config_hash"], prov["data_snapshot_hash"], "D"]
    n_cfg = len(Y.NN_GRID) + len(Y.CA_GRID)
    out_rows: list[tuple[str, str, str, list[float], int]] = []
    for h, tab, size in (("T1", t1, ["mean_ic", "se"]), ("T2", t2, ["r2_gain", "t"])):
        keys = [*size, "p1", "p_holm"]
        out_rows += [(h, m, "|".join(keys), [tab[m][k] for k in keys], 2) for m in STAR]
    trials = [float(n_cfg), float(len(years))]
    out_rows.append(("trials", "NN+CA", "configs_per_refit|refits", trials, n_cfg * len(years)))
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        for h, m, names, vals, k in out_rows:
            value = "|".join(f"{v:.6g}" for v in vals)
            w.writerow([uuid.uuid4().hex[:12], stamp, *head, h, purpose, block, m, "", "",
                        names, value, k, "deep_forecasting.md §5"])  # fmt: skip

    OUT.mkdir(parents=True, exist_ok=True)
    fc.reset_index().assign(month=lambda d: d["month"].astype(str)).to_parquet(
        OUT / f"forecasts_{block}.parquet")  # fmt: skip
    mon = pd.PeriodIndex(fc.index.get_level_values("month"))
    r2 = pd.DataFrame({"r2_vs_M0": 1 - loss.mean() / scale,
                       "r2_vs_M3": 1 - loss.mean() / loss["M3_ridge"].mean()})  # fmt: skip
    mid = mon.year <= (2011 if block == "O" else 1994)
    for name, sel in (("first_half", mid), ("second_half", ~mid)):
        sub = fc.loc[sel]
        r2[f"ic_{name}"] = pd.Series({m: float(ic(sub, m).mean()) for m in t1})
    stab = {}
    for m in t1:
        wide = fc[m].unstack("industry").rank(axis=1)
        stab[m] = float(
            np.nanmean([wide.iloc[k].corr(wide.iloc[k - 1]) for k in range(1, len(wide))])
        )
    r2["rank_stability"] = pd.Series(stab)
    mcs = model_confidence_set(loss[[m for m in models if m.startswith("M") or m in STAR]])
    r2["mcs_p"] = mcs
    pd.DataFrame(t1).T.to_csv(OUT / f"t1_{block}.csv")
    pd.DataFrame(t2).T.to_csv(OUT / f"t2_{block}.csv")
    r2.to_csv(OUT / f"descriptive_{block}.csv")
    (OUT / f"run_{block}.json").write_text(json.dumps(
        {"provenance": prov, "block": block, "T": t, "rows": len(fc), "fixed_b_cv": cv1,
         "torch": torch.__version__, "workers": workers, "selection": recs}, indent=1,
        default=str), "utf-8", newline="\n")  # fmt: skip
    for tab in (pd.DataFrame(t1).T, pd.DataFrame(t2).T, r2):
        print(tab.to_string(), "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["dev", "O"], required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--years", type=int, nargs="*", help="dev only: compute these years and stop")
    a = ap.parse_args()
    main(a.block, a.workers, a.years)
