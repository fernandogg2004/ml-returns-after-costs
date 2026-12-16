"""Tail risk Part B (b): P2 and P3 with the CVaR target on E (tail_risk.md B3; exploratory).

Bootstrap: the Phase 6 confirmatory jobs exactly (seed 20261120, B = 500 outer replicates of
M = 200 paths, point M0 = 2000; S1 costs, gamma = 5, a = 100, H = 120, frozen delta), run for
P0, P2 and P3 on a store whose w* is the CVaR target (experiments/tail/targets_cvar.parquet).
Paths depend only on the seed and the block, so each job is paired with the stored mean-variance
job (data/interim/phase6/confirmatory); P0, which ignores w*, must match it exactly (checked).
Reported: Delta CE = CE(CVaR version) - CE(MV version) for P2 and P3 with sup-t bands at 95%
(exploratory: no family, no Holm). Realized path (actual E chronology, H = T): TWR, MDD,
turnover and the empirical 10% and 2.5% ES of monthly returns, MV and CVaR versions.
  --smoke  K block, B = 2, M = 5, M0 = 10; never logged; output to data/interim/tail/smoke

Run:  python scripts/tail/cvar_e.py [--smoke] [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "phase6"))
from confirmatory_e import (  # type: ignore[import-not-found]  # scripts/phase6, path above
    C0S,
    GAMMA,
    SEED,
    assemble,
    frozen,
    run_jobs,
    seed_jobs,
)

from project.data.holdout import guard_daily, read_holdout
from project.evaluation.bands import sup_t_band
from project.evaluation.bundles import BundleStore, block_months
from project.evaluation.harness import RunState, Setting
from project.evaluation.load import SNAP, build_store, load_store, scenario_costs, ter_map
from project.evaluation.realized import metrics, returns, run_recorded
from project.evaluation.utility import certainty_equivalent
from project.simulator.tax import load_scale

OUT, MV_JOBS = Path("experiments/tail"), Path("data/interim/phase6/confirmatory")
POLICIES = ["P0", "P2", "P3"]  # MV job files hold P0, P1, P2, P3
MV_INDEX = {"P0": 0, "P2": 2, "P3": 3}


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def cvar_store(block: str) -> BundleStore:
    tg = pd.read_parquet(OUT / "targets_cvar.parquet")
    fc = pd.read_parquet("experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    df = guard_daily(pd.read_parquet("data/processed/daily_eur.parquet").set_index("date"),
                     read_holdout(SNAP)).reset_index()  # fmt: skip
    return build_store(block_months(block), tg, fc, df)


def setting(sel: dict[str, Any]) -> tuple[Setting, float]:
    costs, s_p0 = scenario_costs("S1")
    st = Setting(gamma=GAMMA, model="M5", a=100.0, horizon=120, costs=costs, p0_half_spread=s_p0,
                 params={"P3": {"delta": sel["P3"]["delta"]}})  # fmt: skip
    return st, float(sel["k_block_length"])


def ce_grid(w: np.ndarray) -> np.ndarray:
    return np.array([[certainty_equivalent(w[p, c], GAMMA) for c in range(len(C0S))]
                     for p in range(w.shape[0])])  # fmt: skip


def tail_es(r: np.ndarray, q: float) -> float:
    """Empirical ES: minus the mean of the worst ceil(q T) monthly returns."""
    k = max(1, int(np.ceil(q * len(r))))
    return float(-np.sort(r)[:k].mean())


def realized(sel: dict[str, Any], block: str, c0s: list[float]) -> list[dict[str, Any]]:
    st, _ = setting(sel)
    rows = []
    for label, store in (("MV", load_store(block)), ("CVaR", cvar_store(block))):
        t = len(store.months)
        st_t, ter, scale = replace(st, horizon=t), ter_map(store.industries), load_scale()
        for p in ("P2", "P3"):
            for c0 in c0s:
                rep = run_recorded(store, np.arange(t), p, c0, st_t, ter, scale)
                r, m = returns(rep), metrics(rep)
                rows.append({"target": label, "policy": p, "c0": c0, "twr": m["twr"],
                             "mdd": m["mdd"], "turnover": m["turnover"], "wealth": m["wealth"],
                             "es10": tail_es(r, 0.10), "es2_5": tail_es(r, 0.025)})  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    changed = [ln for ln in git("status", "--porcelain").splitlines()
               if "experiments/tail/" not in ln and "experiments/log.csv" not in ln]  # fmt: skip
    if changed and not a.smoke:
        raise SystemExit("the logged run needs a clean tree (besides experiments/tail and the log)")
    sel = frozen()
    block = "K" if a.smoke else "E"
    b, m, m0 = (2, 5, 10) if a.smoke else (500, 200, 2000)
    out = Path("data/interim/tail/smoke" if a.smoke else "data/interim/tail/cvar_e")
    st, mean_block = setting(sel)
    store = cvar_store(block)
    state = RunState(store, st, POLICIES, C0S, ter_map(store.industries), load_scale(), mean_block)
    jobs = seed_jobs(SEED, b, m, m0)
    run_jobs(state, jobs, out, a.workers)
    w_c, bad_c, digest = assemble(out, len(jobs))

    summ: dict[str, Any] = {"block": block, "c0": C0S, "jobs_sha256": digest,
                            "zero_wealth_cvar": np.sum(bad_c, axis=0).tolist()}  # fmt: skip
    if not a.smoke:
        w_mv, _, digest_mv = assemble(MV_JOBS, len(jobs))
        p0_same = all(np.array_equal(x[0], y[0]) for x, y in zip(w_c, w_mv, strict=True))
        if not p0_same:
            raise SystemExit("P0 differs from the stored confirmatory jobs: paths are not paired")
        summ |= {"mv_jobs_sha256": digest_mv, "p0_identical": p0_same, "comparisons": {}}
        pt_c, pt_m = ce_grid(w_c[0]), ce_grid(w_mv[0])
        reps_c = np.array([ce_grid(x) for x in w_c[1:]])
        reps_m = np.array([ce_grid(x[[0, 1, 2, 3]]) for x in w_mv[1:]])
        for p in ("P2", "P3"):
            i, j = POLICIES.index(p), MV_INDEX[p]
            est, d = pt_c[i] - pt_m[j], reps_c[:, i] - reps_m[:, j]
            band = sup_t_band(est, d, 0.05)
            summ["comparisons"][f"{p}: CVaR - MV"] = {
                "delta": est.tolist(), "lower": band.lower.tolist(),
                "upper": band.upper.tolist(), "excluded": band.excluded.tolist(),
                "ce_mv": pt_m[j].tolist(), "ce_cvar": pt_c[i].tolist()}  # fmt: skip
    rows = realized(sel, block, C0S[3:5] if a.smoke else C0S)
    prov = {"git_hash": git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "targets_sha256": hashlib.sha256((OUT / "targets_cvar.parquet").read_bytes()
                                             ).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    if not a.smoke:  # rule 7: log before writing or printing
        stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            for name, c in summ["comparisons"].items():
                wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                    prov["data_snapshot_hash"], "T", "", "exploratory", "E:2012-01..2023-09",
                    "M5", name, "primary S1", "Delta|lower|upper",
                    "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("delta", "lower", "upper")),
                    1, "tail_risk.md B3; grid C0 " + f(f"{x:g}" for x in C0S)])  # fmt: skip
    dest = Path("data/interim/tail/smoke") if a.smoke else OUT
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "cvar_realized.csv", index=False)
    (dest / "cvar_e.yaml").write_text(yaml.safe_dump({"provenance": prov, **summ},
                                                     sort_keys=False), "utf-8")  # fmt: skip
    print(f"done: outputs in {dest}")


if __name__ == "__main__":
    main()
