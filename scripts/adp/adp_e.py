"""Robust target and P5 on E (docs/math/adp.md §6; exploratory, logged once).

Bootstrap: the Phase 6 confirmatory jobs exactly (seed 20261120, B = 500 replicates of M = 200
paths, M0 = 2000 point paths; S1 costs, gamma = 5, a = 100, H = 120), in two legs:
  robust  P0, P2, P3 (frozen delta) on a store whose w* is w^R with eps = kappa ||P mu||, kappa = 1
  p5      P0, P5 (frozen h, b_j, growth: config/experiments/adp_selected.yaml) with the usual w*
Paths depend only on the seed and the block, so every policy is paired path by path with the
stored P2 and P3; P0 must match the stored values exactly in both legs (checked).
Bands: Delta CE, sup-t 95% over C0, four comparisons, no correction across them (§6.1).
Descriptive (§6.2): P2 and P3 for kappa = 0.5, 2 and equal weight on the point paths; the realized
E path; how often P5 trades.
  --smoke  K block, B = 12, M = 5, M0 = 12: structure and timing only, never logged

Run:  python scripts/adp/adp_e.py [--smoke] [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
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

from project.evaluation.bands import sup_t_band
from project.evaluation.bundles import BundleStore, path_from_indices
from project.evaluation.harness import RunState, Setting, index_paths, make_policy, wealth
from project.evaluation.load import SNAP, load_store, scenario_costs, ter_map
from project.evaluation.realized import metrics, returns, run_recorded
from project.evaluation.utility import ce_diff_standard_error, certainty_equivalent
from project.policies.adp import P5
from project.policies.robust import radius, robust_target
from project.simulator.run import run_path
from project.simulator.tax import load_scale

OUT, MV_JOBS = Path("experiments/adp"), Path("data/interim/phase6/confirmatory")
FREEZE = Path("config/experiments/adp_selected.yaml")
MV = {"P0": 0, "P2": 2, "P3": 3}  # rows of the stored jobs (P0, P1, P2, P3)
LEGS = {"robust": ["P0", "P2", "P3"], "p5": ["P0", "P5"]}
COMPARISONS = {  # name: (leg, row in the leg, stored policy)
    "P2: robust - MV": ("robust", 1, "P2"), "P3: robust - MV": ("robust", 2, "P3"),
    "P5 - P3": ("p5", 1, "P3"), "P5 - P2": ("p5", 1, "P2"),
}  # fmt: skip
DESC_KAPPAS = (0.5, 2.0, np.inf)
_D: list[Any] = []


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def robust_store(store: BundleStore, kappa: float) -> BundleStore:
    """The same store with w* replaced by w^R(kappa); kappa = inf is equal weight."""
    mu, (t, n) = store.mu["M5"], store.mu["M5"].shape
    if np.isinf(kappa):
        w = np.full((t, n), 1 / n)
    else:
        w = np.array([robust_target(mu[k], store.sigma[k], GAMMA, radius(mu[k], kappa)).w
                      for k in range(t)])  # fmt: skip
    return replace(store, w_star={("M5", GAMMA): w})


def ce_grid(w: np.ndarray) -> np.ndarray:
    return np.array([[certainty_equivalent(x, GAMMA) for x in row] for row in w])


def _dinit(stores: dict[float, BundleStore], st: Setting, block: float, m0: int) -> None:
    store = next(iter(stores.values()))
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])  # child 0: point paths
    paths = index_paths(rng, len(store.months), block, m0, st.horizon, False)
    _D[:] = [stores, st, ter_map(store.industries), load_scale(), paths]


def _dchunk(spec: tuple[float, int, int]) -> np.ndarray:
    kappa, lo, hi = spec
    stores, st, ter, scale, paths = _D
    return wealth(stores[kappa], paths[lo:hi], ["P2", "P3"], C0S, st, ter, scale)[0]


def _p5_months(j: int) -> list[float]:
    """Share of months with a band trade on point path j, per C0."""
    stores, st, ter, scale, paths = _D
    path, sig, mu = path_from_indices(stores[1.0], paths[j], ter, "M5", GAMMA, 2)
    out = []
    for c0 in C0S:
        pol = make_policy("P5", sig, mu, c0, st, scale)
        assert isinstance(pol, P5)
        run_path(path, pol, c0, st.a, st.costs, scale)
        out.append(float(np.mean([d > 0 for d in pol.chosen])))
    return out


def realized(stores: dict[str, BundleStore], st: Setting) -> list[dict[str, Any]]:
    rows = []
    for label, pols in (("MV", ["P2", "P3", "P5"]), ("robust", ["P2", "P3"])):
        store = stores[label]
        t = len(store.months)
        for p in pols:
            for c0 in C0S:
                rep = run_recorded(store, np.arange(t), p, c0, replace(st, horizon=t),
                                   ter_map(store.industries), load_scale())  # fmt: skip
                m = metrics(rep)
                rows.append({"target": label, "policy": p, "c0": c0, "twr": m["twr"],
                             "mdd": m["mdd"], "turnover": m["turnover"], "wealth": m["wealth"],
                             "sd_monthly": float(np.std(returns(rep), ddof=1))})  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    changed = [x for x in git("status", "--porcelain").splitlines()
               if "experiments/adp/" not in x and "experiments/log.csv" not in x]  # fmt: skip
    if not a.smoke and (changed or not git("ls-files", str(FREEZE))):
        raise SystemExit("the logged run needs a clean tree and a committed freeze file")
    prov = {"git_hash": git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "freeze_sha256": hashlib.sha256(FREEZE.read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    sel, frz = frozen(), yaml.safe_load(FREEZE.read_text("utf-8"))
    block, b, m, m0 = ("K", 12, 5, 12) if a.smoke else ("E", 500, 200, 2000)
    tmp = Path("data/interim/adp/smoke" if a.smoke else "data/interim/adp/e")
    costs, s_p0 = scenario_costs("S1")
    p5 = {"h": frz["run_h"], "b": tuple(frz["b"]), "growth": frz["growth"]}
    st = Setting(gamma=GAMMA, model="M5", a=100.0, horizon=120, costs=costs, p0_half_spread=s_p0,
                 params={"P3": {"delta": sel["P3"]["delta"]}, "P5": p5})  # fmt: skip
    mean_block = float(sel["k_block_length"])
    mv = load_store(block)
    rob = robust_store(mv, float(frz["kappa"]))
    jobs = seed_jobs(SEED, b, m, m0)
    w: dict[str, list[np.ndarray]] = {}
    summ: dict[str, Any] = {"block": block, "c0": C0S, "freeze": {"kappa": frz["kappa"], **p5,
                            "b": list(p5["b"])}, "zero_wealth": {}, "jobs_sha256": {},
                            "seconds": {}}  # fmt: skip
    for leg, store in (("robust", rob), ("p5", mv)):
        t0 = time.time()
        state = RunState(store, st, LEGS[leg], C0S, ter_map(mv.industries), load_scale(),
                         mean_block)  # fmt: skip
        run_jobs(state, jobs, tmp / leg, a.workers)
        w[leg], bad, summ["jobs_sha256"][leg] = assemble(tmp / leg, len(jobs))
        summ["zero_wealth"][leg] = np.sum(bad, axis=0).tolist()
        summ["seconds"][leg] = round(time.time() - t0, 1)
    if a.smoke:
        base = [np.stack([x[0]] * 4) for x in w["robust"]]  # structure only
    else:
        base, _, summ["jobs_sha256"]["stored"] = assemble(MV_JOBS, len(jobs))
    for leg in LEGS:
        if not all(np.array_equal(x[0], y[0]) for x, y in zip(w[leg], base, strict=True)):
            raise SystemExit(f"P0 of leg {leg} differs from the stored jobs: paths not paired")
    summ["p0_identical"], summ["comparisons"] = True, {}
    for name, (leg, i, ref) in COMPARISONS.items():
        j = MV[ref]
        d = np.array([ce_grid(x[[i]])[0] - ce_grid(y[[j]])[0]
                      for x, y in zip(w[leg], base, strict=True)])  # fmt: skip
        band = sup_t_band(d[0], d[1:], 0.05)
        summ["comparisons"][name] = {
            "delta": d[0].tolist(), "lower": band.lower.tolist(), "upper": band.upper.tolist(),
            "sigma": band.se.tolist(), "crit": float(band.crit),
            "excluded": band.excluded.tolist(),
            "ce_new": ce_grid(w[leg][0][[i]])[0].tolist(),
            "ce_ref": ce_grid(base[0][[j]])[0].tolist(),
            "mc_se": [ce_diff_standard_error(w[leg][0][i, c], base[0][j, c], GAMMA)
                      for c in range(len(C0S))],
        }  # fmt: skip
    stores = {1.0: mv} | {k: robust_store(mv, k) for k in DESC_KAPPAS}
    step, nshare = (6, 4) if a.smoke else (50, 200)
    specs = [(k, lo, min(lo + step, m0)) for k in DESC_KAPPAS for lo in range(0, m0, step)]
    with ProcessPoolExecutor(a.workers, initializer=_dinit,
                             initargs=(stores, st, mean_block, m0)) as ex:  # fmt: skip
        parts = list(ex.map(_dchunk, specs))
        shares = np.array(list(ex.map(_p5_months, range(nshare))))
    summ["descriptive"] = {}
    for k in DESC_KAPPAS:
        x = np.concatenate([p for s, p in zip(specs, parts, strict=True) if s[0] == k], axis=2)
        for i, pol in enumerate(("P2", "P3")):
            key = f"{pol}: " + ("equal weight" if np.isinf(k) else f"kappa={k:g}")
            summ["descriptive"][key] = {
                "ce": ce_grid(x[[i]])[0].tolist(),
                "minus_mv": (ce_grid(x[[i]])[0] - ce_grid(base[0][[MV[pol]]])[0]).tolist(),
                "mc_se": [ce_diff_standard_error(x[i, c], base[0][MV[pol], c], GAMMA)
                          for c in range(len(C0S))]}  # fmt: skip
    summ["p5_band_month_share"] = {"paths": nshare, "mean": shares.mean(axis=0).tolist()}
    rows = realized({"MV": mv, "robust": rob}, st)
    if not a.smoke:  # rule 7: log before writing or printing
        stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
        lines = [("exploratory", name, "Delta|lower|upper",
                  "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("delta", "lower", "upper")),
                  len(COMPARISONS)) for name, c in summ["comparisons"].items()]  # fmt: skip
        lines += [("descriptive", name, "CE|minus_MV",
                   "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("ce", "minus_mv")), "")
                  for name, c in summ["descriptive"].items()]  # fmt: skip
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            for purpose, name, metric, value, n in lines:
                csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"],
                    prov["config_hash"], prov["data_snapshot_hash"], "A", "", purpose,
                    "E:2012-01..2023-09", "M5", name, "primary S1", metric, value, n,
                    "adp.md §6; grid C0 " + f(f"{x:g}" for x in C0S)])  # fmt: skip
    dest = tmp if a.smoke else OUT
    pd.DataFrame(rows).to_csv(dest / "realized.csv", index=False)
    (dest / "adp_e.yaml").write_text(yaml.safe_dump({"provenance": prov, **summ}, sort_keys=False),
                                     encoding="utf-8", newline="\n")  # fmt: skip
    print(f"done: outputs in {dest}; seconds {summ['seconds']}")


if __name__ == "__main__":
    main()
