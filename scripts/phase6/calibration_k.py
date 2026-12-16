"""6(g) calibration on K (docs/math/evaluation.md §6 and §6.1).

Primary configuration (gamma 5, a = 100, H = 120, F, F_plan = 0, spread S1, tax on, M5) at
C0 = 1,000 on the actual K (143 bundle months); root seed 20261125, children P3 and P4.
  P3  6 deltas + P2 (reference, the delta -> inf limit, not a candidate) on the same M_K paths
  P4  the 12 (K, P_min, no-rebuy) configurations of D-008 on the same 20 paths, 20-s limit
Selection: evaluation.calibration.select (argmax, tie set within 2 paired s.e., less trading).
Order (§6.1): per policy, all wealth -> log rows (purpose = calibration) -> calibration.yaml;
values are printed only after both are written. Per-path results go to calibration_jobs.jsonl
as they finish, so an interrupted run resumes (a job is one configuration on one path).
Run:  python scripts/phase6/calibration_k.py [--m-k 500 --m-p4 20 --workers 12]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from coverage_study import _git

from project.evaluation.blocklength import block_length
from project.evaluation.bundles import BundleStore, path_from_indices
from project.evaluation.calibration import p3_key, p4_key, select
from project.evaluation.harness import Setting, index_paths, make_policy
from project.evaluation.load import load_store, ter_map
from project.evaluation.utility import ce_standard_error, certainty_equivalent
from project.policies.miqp import P4Params
from project.simulator.engine import Costs
from project.simulator.run import run_path
from project.simulator.tax import load_scale

ROOT, C0, GAMMA, H, P4_LIMIT = 20261125, 1000.0, 5.0, 120, 20.0
DELTAS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25)
P4_GRID: list[dict[str, Any]] = [
    {"K": k, "p_min": p, "no_rebuy": nr} for k in (5, 10, 49) for p in (0.0, 100.0)
    for nr in (False, True)
]  # fmt: skip
OUT, SNAP = Path("experiments/phase6"), Path("config/data_snapshot.yaml")


def primary_costs() -> Costs:
    """F, F_plan (primary) and the S1 industry half-spread: P2-P4 hold industry ETFs only."""
    b = yaml.safe_load(Path("config/frictions.yaml").read_text("utf-8"))["broker"]
    s = b["spread"]["scenarios"][b["spread"]["primary_scenario"]]["IND"]
    plan = b["fee_plan_execution"]["scenarios"]["plan_fee_0"]["value"]
    return Costs(float(b["fee_regular_order"]["value"]), float(plan), float(s))


def k_block(store: BundleStore) -> dict[str, Any]:
    """evaluation.md §4 rule on K; the np-package K_N and c are a logged sensitivity only."""
    mon = (1 + store.daily).groupby(pd.DatetimeIndex(store.daily.index).to_period("M")).prod() - 1
    mkt = mon["_MKT"].to_numpy()
    active = (store.w_star[("M5", GAMMA)] * mon[store.industries].to_numpy()).sum(axis=1) - mkt
    pw = [block_length(mkt), block_length(active)]
    kn = math.ceil(math.log10(len(mkt)))
    alt = [block_length(x, kn=kn, c=1.959963984540054) for x in (mkt, active)]
    return {"mean_block": max(1.0, round(max(pw))), "pw_mkt_active": pw, "np_sensitivity": alt}


_S: list[Any] = []


def _init(store: BundleStore, st: Setting) -> None:
    _S[:] = [store, st, ter_map(store.industries), load_scale()]


def job(spec: tuple[str, int, int, list[int]]) -> dict[str, Any]:
    """One configuration on one path: harness.wealth's inner loop, keeping P4's audit trail."""
    name, c, j, idx = spec
    store, st, ter, scale = _S
    if name == "P3":
        st = replace(st, params={"P3": {"delta": DELTAS[c]}})
    elif name == "P4":
        st = replace(st, params={"P4": {"params": P4Params(**P4_GRID[c], time_limit=P4_LIMIT)}})
    path, sig, mu = path_from_indices(store, np.array(idx), ter, st.model, st.gamma, st.plan_dom)
    pol = make_policy(name, sig, mu, C0, st, scale)
    res = run_path(path, pol, C0, st.a, st.costs, scale, tax_on=st.tax_on)
    out = {"name": name, "c": c, "j": j, "w": res.wealth_after_tax, "bad": int(res.violation)}
    if name == "P4":
        sol = pol.solves  # type: ignore[attr-defined]
        out |= {"status": [s.status for s in sol], "found": [s.found for s in sol],
                "gap": [abs(s.objective - s.bound) for s in sol],
                "obj": [s.objective for s in sol], "fallbacks": len(pol.fallbacks)}  # type: ignore[attr-defined]  # fmt: skip
    return out


def p4_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """D-008 report: time-limited share, P2 fallbacks, absolute and relative gap quantiles."""
    st = [s for r in rows for s in r["status"]]
    gap = np.array([g for r in rows for g, f in zip(r["gap"], r["found"], strict=True) if f])
    obj = np.array([o for r in rows for o, f in zip(r["obj"], r["found"], strict=True) if f])
    rel = gap / np.maximum(np.abs(obj), 1e-12)
    q = (0.5, 0.9, 1.0)
    return {"solves": len(st), "time_limited_share": float(np.mean([s == "timelimit" for s in st])),
            "fallbacks": int(sum(r["fallbacks"] for r in rows)),
            "abs_gap_q50_q90_max": np.quantile(gap, q).tolist() if gap.size else [],
            "rel_gap_q50_q90_max": np.quantile(rel, q).tolist() if rel.size else []}  # fmt: skip


def summarize(
    rows: list[dict[str, Any]], name: str, configs: list[Any], key: Any
) -> dict[str, Any]:
    """wealth[config, path] from the job rows -> CE, s.e., paired gaps, ties, chosen config."""
    by = {(r["c"], r["j"]): r for r in rows if r["name"] == name}
    m = 1 + max(j for _, j in by)
    w = np.array([[by[c, j]["w"] for j in range(m)] for c in range(len(configs))])
    sel = select(w, GAMMA, configs, key)
    out = {"configs": configs, "ce": list(sel.ce), "se": [ce_standard_error(x, GAMMA) for x in w],
           "gap": list(sel.gap), "gap_se": list(sel.gap_se), "best": sel.best,
           "ties": list(sel.ties), "chosen": configs[sel.chosen], "paths": m,
           "violations": [sum(by[c, j]["bad"] for j in range(m)) for c in range(len(w))],
           }  # fmt: skip
    if name == "P4":
        out["quality"] = [p4_quality([by[c, j] for j in range(m)]) for c in range(len(configs))]
    return out


def log_rows(summ: dict[str, Any], name: str, prov: dict[str, str]) -> None:
    """One `calibration` row per configuration (+ the P2 reference on the P3 paths)."""
    stamp, n = datetime.now(UTC).isoformat(timespec="seconds"), len(summ["configs"])
    items = [(f"{name}({json.dumps(c, sort_keys=True)})", summ["ce"][i], summ["se"][i],
              summ["gap"][i], summ["gap_se"][i], "")
             for i, c in enumerate(summ["configs"])]  # fmt: skip
    if "p2_reference" in summ:
        ref = summ["p2_reference"]
        items.append(("P2", ref["ce"], ref["se"], float("nan"), float("nan"), "; reference"))
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        for pol, ce, se, gap, gse, note in items:
            csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"],
                prov["config_hash"], prov["data_snapshot_hash"], "6", "", "calibration",
                "K:2000-02..2011-12", "M5", pol, "calibration-K C0=1000",
                "CE|se|gap_to_best|gap_se", f"{ce:.6g}|{se:.4g}|{gap:.4g}|{gse:.4g}", str(n),
                "evaluation.md §6.1" + note])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    for k, v in {"m-k": 500, "m-p4": 20, "workers": 12}.items():
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--skip-p4", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dirty = "-dirty" if _git("status", "--porcelain") else ""
    prov = {"git_hash": _git("rev-parse", "HEAD") + dirty,
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    store, costs = load_store("K"), primary_costs()
    blk, st = k_block(store), Setting(gamma=GAMMA, model="M5", horizon=H, costs=costs)
    kids, t = np.random.SeedSequence(ROOT).spawn(2), len(store.months)
    paths = [index_paths(np.random.default_rng(k), t, blk["mean_block"], m, H, False).tolist()
             for k, m in zip(kids, (a.m_k, a.m_p4), strict=True)]  # fmt: skip
    p3_jobs = [(n, c, j, idx) for j, idx in enumerate(paths[0])
               for n, c in [("P2", -1)] + [("P3", c) for c in range(len(DELTAS))]]  # fmt: skip
    p4_jobs = [("P4", c, j, idx) for j, idx in enumerate(paths[1]) for c in range(len(P4_GRID))]
    log = a.out / "calibration_jobs.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    summary: dict[str, Any] = {"provenance": prov, "args": {k: str(v) for k, v in vars(a).items()},
                               "block": blk, "costs": vars(costs), "c0": C0}  # fmt: skip
    for phase, jobs in (("P3", p3_jobs), ("P4", [] if a.skip_p4 else p4_jobs)):
        if not jobs:
            continue
        done = {(r["name"], r["c"], r["j"]) for r in rows}
        todo = [x for x in jobs if (x[0], x[1], x[2]) not in done]
        with (ProcessPoolExecutor(a.workers, initializer=_init, initargs=(store, st)) as ex,
              log.open("a", encoding="utf-8", newline="\n") as fh):  # fmt: skip
            for res in ex.map(job, todo):
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                rows.append(res)
        if phase == "P3":
            summ = summarize(rows, "P3", [{"delta": d} for d in DELTAS], p3_key)
            p2 = np.array([r["w"] for r in sorted(rows, key=lambda r: r["j"]) if r["name"] == "P2"])
            summ["p2_reference"] = {"ce": certainty_equivalent(p2, GAMMA),
                                    "se": ce_standard_error(p2, GAMMA)}  # fmt: skip
        else:
            summ = summarize(rows, "P4", P4_GRID, p4_key)
        if not a.no_log:  # §6.1: logged before anything is inspected
            log_rows(summ, phase, prov)
        summary[phase] = summ
        text = yaml.safe_dump(summary, sort_keys=False)
        (a.out / "calibration.yaml").write_text(text, "utf-8", newline="\n")
    print(yaml.safe_dump({k: summary[k] for k in ("block", "P3", "P4") if k in summary},
                         sort_keys=False))  # fmt: skip


if __name__ == "__main__":
    main()
