"""Snooping s3: PBO of the two calibration families on the realized K path (data_snooping.md §2).

Each of the 18 calibration configurations (P3: 6 deltas; P4: the 12 D-008 settings) runs ONCE
along the actual chronology of K (index path 0..T-1, H = T = 143 months), primary configuration
as in calibration_k.py (M5, gamma = 5, F = 1, F_plan = 0, S1 industry half-spread), C0 = 1,000.
The monthly after-tax TWR series r_{n,t} enters CSCV as x = log(1 + r), S = 16, gamma = 5.
K was the calibration block: no new information enters the frozen choices; E and H untouched.
Rows go to experiments/log.csv before the summary is written or printed (rule 7).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "phase6"))
from calibration_k import C0, DELTAS, GAMMA, P4_GRID, P4_LIMIT, SNAP, primary_costs
from coverage_study import _git

from project.evaluation.harness import Setting
from project.evaluation.load import load_store, ter_map
from project.evaluation.pbo import growth, pbo
from project.evaluation.realized import returns, run_recorded
from project.policies.miqp import P4Params
from project.simulator.tax import load_scale

OUT, LOG, S = Path("experiments/snooping"), Path("experiments/log.csv"), 16
FAMILIES = {"P3": [{"delta": d} for d in DELTAS], "P4": P4_GRID}
NOTE = f"data_snooping.md §2; CSCV S={S}; gamma={GAMMA:g}; C0={C0:g}"
_W: list[Any] = []


def _init(st: Setting) -> None:
    store = load_store("K")
    _W[:] = [store, st, ter_map(store.industries), load_scale()]


def job(spec: tuple[str, int]) -> dict[str, Any]:
    name, c = spec
    store, st, ter, scale = _W
    if name == "P3":
        st = replace(st, params={"P3": {"delta": DELTAS[c]}})
    else:
        st = replace(st, params={"P4": {"params": P4Params(**P4_GRID[c], time_limit=P4_LIMIT)}})
    rep = run_recorded(store, np.arange(len(store.months)), name, C0, st, ter, scale)
    return {"name": name, "c": c, "r": returns(rep).tolist(), "violation": bool(rep.violation),
            "wealth": float(rep.wealth)}  # fmt: skip


def family(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    mine = sorted((r for r in rows if r["name"] == name), key=lambda r: r["c"])
    x = np.log1p(np.array([r["r"] for r in mine]).T)  # (T, N)
    res = pbo(x, GAMMA, S)
    return {"n": x.shape[1], "t": x.shape[0], "pbo": res.pbo, "slope": res.slope,
            "p_oos_loss": res.p_oos_loss, "n_splits": res.n_splits,
            "lambda_quartiles": np.quantile(res.lam, [0.25, 0.5, 0.75]).tolist(),
            "g_full": growth(x, GAMMA).tolist(), "configs": FAMILIES[name],
            "violations": sum(r["violation"] for r in mine)}  # fmt: skip


def log_rows(summ: dict[str, Any], prov: dict[str, str]) -> None:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for name, v in summ.items():
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                         prov["data_snapshot_hash"], "S", "", "diagnostic",
                         "K:2000-02..2011-12 (in-sample)", "M5", name, "realized",
                         "PBO|slope|P(g_oos<0)",
                         f"{v['pbo']:.6g}|{v['slope']:.6g}|{v['p_oos_loss']:.6g}", v["n"],
                         NOTE])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true", help="P3 only, not logged, under data/")
    a = ap.parse_args()
    if not a.smoke and _git("status", "--porcelain", "--", ".", ":(exclude)experiments"):
        raise SystemExit("a logged run needs a clean tree")
    out = Path("data/interim/snooping_smoke") if a.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    prov = {"git_hash": _git("rev-parse", "HEAD"),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    t = len(load_store("K").months)
    st = Setting(gamma=GAMMA, model="M5", horizon=t, costs=primary_costs())
    names = ["P3"] if a.smoke else ["P3", "P4"]
    jobs = [(n, c) for n in names for c in range(len(FAMILIES[n]))]
    log = out / "pbo_jobs.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(r["name"], r["c"]) for r in rows}
    with (ProcessPoolExecutor(a.workers, initializer=_init, initargs=(st,)) as ex,
          log.open("a", encoding="utf-8", newline="\n") as fh):  # fmt: skip
        for res in ex.map(job, [j for j in jobs if j not in done]):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            rows.append(res)
            print(f"done {res['name']} config {res['c']}", flush=True)
    summ = {n: family(rows, n) for n in names}
    if not a.smoke:
        log_rows(summ, prov)
    doc = {"provenance": prov, "spec": "docs/math/data_snooping.md §2", "s": S, "gamma": GAMMA,
           "c0": C0, "families": summ}  # fmt: skip
    (out / "pbo.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8", newline="\n")
    if not a.smoke:  # a smoke run checks the plumbing only and shows no result
        print(yaml.safe_dump({n: {k: v[k] for k in ("pbo", "slope", "p_oos_loss")}
                              for n, v in summ.items()}))  # fmt: skip


if __name__ == "__main__":
    main()
