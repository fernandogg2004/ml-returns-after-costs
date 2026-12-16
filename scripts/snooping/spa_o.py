"""Snooping s4: Reality Check, SPA and stepM on O, with the size calibrated to the data
(docs/math/data_snooping.md §1, §9 option 1).

IC version: d = monthly Spearman IC of 21 candidates (8 characteristics in both signs, M1-M5)
against "no forecast" (IC 0). Loss version: d = MSE(M0) - MSE(M_k), k = 1..5, cross-sectional
mean squared error per month. Order (rule 7): size simulation from the dependence of d only ->
size rows logged -> real-data statistics -> rows logged -> yaml written -> printed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).parents[1] / "phase6"))
from coverage_study import _git
from run_factor_research import FEATURES, O_START, block

from project.data.panel import load_panel
from project.evaluation.bootstrap import stationary_indices
from project.evaluation.inference import flat_months, ic_series
from project.evaluation.snooping import common_block, fit_null, run, simulate_null, spa_test

OUT, LOG, SNAP = (
    Path("experiments/snooping"),
    Path("experiments/log.csv"),
    Path("config/data_snapshot.yaml"),
)
ROOT, B, B_SIZE, REPS, TARGET = 20261214, 10_000, 999, 1_000, "r_next_dm"
MODELS = ["M1_histmean", "M2_ols3", "M3_ridge", "M4_enet", "M5_lgbm"]


def series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Base IC series (8 characteristics + 5 models) and the loss differentials, common months."""
    o = block(load_panel(), O_START, None)  # holdout-guarded loader
    ic = {f: ic_series(o, f, TARGET) for f in FEATURES}
    fc = pd.read_parquet("experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    fc = fc.set_index(["month", "industry"])
    for m in MODELS:  # a forecast that is constant across industries ranks nothing: IC = 0
        flat = flat_months(fc[m])
        with np.errstate(invalid="ignore"):  # the flat months, replaced next
            raw = ic_series(fc, m, TARGET)
        ic[m] = raw.where(~flat, 0.0)
    base = pd.DataFrame(ic)
    if base.isna().any().any():
        raise SystemExit(f"undefined IC months: {base.isna().sum().to_dict()}")
    err = {m: (fc[TARGET] - fc[m]) ** 2 for m in ["M0_zero", *MODELS]}
    mse = pd.DataFrame(err).groupby(level="month").mean()
    loss = pd.DataFrame({m: mse["M0_zero"] - mse[m] for m in MODELS}).loc[base.index]
    return base, loss


def ic_panel(base: np.ndarray) -> np.ndarray:
    """(T, 21): characteristics, their sign flips, models (base columns: 8 chars then 5 models)."""
    n = len(FEATURES)
    return np.c_[base[:, :n], -base[:, :n], base[:, n:]]


def size(base: np.ndarray, flip: bool, rng: np.random.Generator) -> dict[str, Any]:
    null = fit_null(base)
    p = {"rc": [], "spa_c": []}
    for _ in range(REPS):
        x = simulate_null(null, len(base), rng)
        d = ic_panel(x) if flip else x
        r = spa_test(d, stationary_indices(len(d), max(1.0, common_block(d)), B_SIZE, rng))
        p["rc"].append(r.p_rc)
        p["spa_c"].append(r.p_spa_c)
    out: dict[str, Any] = {"phi": null.phi.tolist(), "reps": REPS, "b": B_SIZE}
    for k, v in p.items():
        rate = float(np.mean(np.array(v) < 0.05))
        half = 1.96 * np.sqrt(rate * (1 - rate) / REPS)
        out[k] = {"size": rate, "ci95": [float(rate - half), float(rate + half)],
                  "alpha_star": float(np.quantile(v, 0.05))}  # fmt: skip
    return out


def real(
    d: np.ndarray, names: list[str], cal: dict[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    r, rej = run(d, B, rng)
    return {"t": len(d), "k": d.shape[1], "mean_block": r.mean_block, "t_rc": r.t_rc,
            "t_spa": r.t_spa, "p_rc": r.p_rc, "p_spa_l": r.p_spa_l, "p_spa_c": r.p_spa_c,
            "p_spa_u": r.p_spa_u, "stepm": [names[k] for k in rej],
            "reject_size_adjusted": {"rc": r.p_rc < cal["rc"]["alpha_star"],
                                     "spa_c": r.p_spa_c < cal["spa_c"]["alpha_star"]},
            "best": names[int(np.argmax(r.dbar / r.omega))],
            "dbar": dict(zip(names, r.dbar.tolist(), strict=True))}  # fmt: skip


def log(rows: list[tuple[str, str, str, str]], prov: dict[str, str]) -> None:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for version, metric, value, k in rows:
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                         prov["data_snapshot_hash"], "S", "", "diagnostic", "O:2000-01..2023-09",
                         version, "", "", metric, value, k,
                         "data_snooping.md §1, §9 option 1"])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="20 reps, B 199; not logged, no output")
    ap.add_argument(
        "--no-log",
        action="store_true",
        help="rewrite spa.yaml after a logged run with the same commit and seed",
    )
    ap.add_argument("--commit", default="", help="with --no-log: the logged run's commit")
    a = ap.parse_args()
    global REPS, B
    if a.smoke:
        REPS, B = 20, 199
    elif _git("status", "--porcelain", "--", ".", ":(exclude)experiments"):
        raise SystemExit("a logged run needs a clean tree")
    prov = {"git_hash": a.commit or _git("rev-parse", "HEAD"),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    rng_size, rng_real = (np.random.default_rng(s) for s in np.random.SeedSequence(ROOT).spawn(2))
    base, loss = series()
    names = FEATURES + [f"-{f}" for f in FEATURES] + MODELS
    cal = {
        "ic": size(base.to_numpy(), True, rng_size),
        "mse": size(loss.to_numpy(), False, rng_size),
    }
    if a.smoke:
        print("smoke ok:", base.shape, loss.shape)
        return
    kk = {"ic": "21", "mse": "5"}
    if not a.no_log:
        log([(v, f"size {k}|alpha*", f"{c[k]['size']:.4g}|{c[k]['alpha_star']:.4g}", kk[v])
             for v, c in cal.items() for k in ("rc", "spa_c")], prov)  # fmt: skip
    res = {"ic": real(ic_panel(base.to_numpy()), names, cal["ic"], rng_real),
           "mse": real(loss.to_numpy(), MODELS, cal["mse"], rng_real)}  # fmt: skip
    rows = [(v, "p_rc|p_spa_c|stepM", f"{r['p_rc']:.4g}|{r['p_spa_c']:.4g}|{';'.join(r['stepm'])}",
             str(r["k"])) for v, r in res.items()]  # fmt: skip
    if a.no_log:  # the rerun must reproduce the logged rows exactly
        print("\n".join("|".join(x) for x in rows))
    else:
        log(rows, prov)
    doc = {"provenance": prov, "spec": "docs/math/data_snooping.md §1, §9", "months":
           [str(base.index[0]), str(base.index[-1])], "size": cal, "results": res}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spa.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8", newline="\n")
    print(yaml.safe_dump({v: {k: r[k] for k in ("p_rc", "p_spa_c", "stepm", "reject_size_adjusted")}
                          for v, r in res.items()}))  # fmt: skip


if __name__ == "__main__":
    main()
