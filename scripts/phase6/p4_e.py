"""6(h3f): P4, exploratory, on E (docs/math/secondary_runs.md §6; D-008).

P0, P1, P2, P4 on common paths at C0 in {1k, 10k, 50k}; primary configuration (S1, P0 pays
s_P0) with the frozen P4 (K 5, P_min 0, no-rebuy, 20-s limit, gap 1e-4). Root seed 20261128;
child 0 is the point estimate (M0 paths on the actual block), child k + 1 outer replicate k
(M paths), drawn exactly as harness._replicate draws them. A unit of work is one path with
every policy and C0 (P4's solves dominate), appended to <out>/units.jsonl as it finishes, so a
run resumes; one unit per path also keeps 12 workers busy (the M0 point job alone would not).
  --profile   §6 gate on K: wall seconds of 12 units on 12 workers -> profile_p4.yaml
  --block K   smoke run, never logged, small --budget, outputs under --out
  --block E   the logged run: clean tree, committed freeze and profile, the profile's budget
Bands: Delta +/- 1.96 sigma, nominal normal approximation (B = 20 is too few for percentile-t).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from calibration_k import p4_quality
from confirmatory_e import frozen
from coverage_study import _git

from project.evaluation.bundles import BundleStore, path_from_indices
from project.evaluation.harness import Setting, check_group, costs_for, index_paths, make_policy
from project.evaluation.load import load_store, scenario_costs, ter_map
from project.evaluation.utility import ce_diff_standard_error, certainty_equivalent
from project.policies.miqp import P4Params
from project.simulator.run import run_path
from project.simulator.tax import load_scale

SEED, GAMMA, A, H = 20261128, 5.0, 100.0, 120
C0S = [1000.0, 10000.0, 50000.0]
POLICIES = ["P0", "P1", "P2", "P4"]
FULL, HALF, GATE_HOURS = (20, 20, 100), (10, 10, 50), 72.0  # (B, M, M0); §6 gate
OUT = Path("experiments/phase6")
PROFILE, RESULT = OUT / "profile_p4.yaml", OUT / "p4_e.yaml"
RUN_OUTPUTS = (":(exclude)experiments/log.csv", ":(exclude)" + RESULT.as_posix())
COMPARISONS = {"P4-P0": (3, 0), "P4-P1": (3, 1), "P4-P2": (3, 2)}  # rows of POLICIES
Z = 1.96  # §6: nominal normal-approximation band

Unit = tuple[int, int, list[int]]  # (child k, path j, month indices)


def setting(sel: dict[str, Any]) -> Setting:
    costs, s_p0 = scenario_costs("S1")
    f = sel["P4"]
    p4 = P4Params(K=int(f["K"]), p_min=float(f["p_min"]), no_rebuy=bool(f["no_rebuy"]),
                  time_limit=float(f["time_limit"]))  # fmt: skip
    return Setting(gamma=GAMMA, model="M5", a=A, horizon=H, costs=costs, p0_half_spread=s_p0,
                   params={"P4": {"params": p4}})  # fmt: skip


def units(seed: int, b: int, m: int, m0: int, t: int, mean_block: float, h: int) -> list[Unit]:
    """Every path of every child, child k's drawn with default_rng(kid k) as in _replicate."""
    out: list[Unit] = []
    for k, kid in enumerate(np.random.SeedSequence(seed).spawn(b + 1)):
        idx = index_paths(np.random.default_rng(kid), t, mean_block, m if k else m0, h, k > 0)
        out += [(k, j, row.tolist()) for j, row in enumerate(idx)]
    return out


_S: list[Any] = []


def _init(store: BundleStore, st: Setting) -> None:
    _S[:] = [store, st, ter_map(store.industries), load_scale()]


def job(unit: Unit) -> dict[str, Any]:
    """One path: harness.wealth's inner loop (w, violation per policy x C0) and P4's audit."""
    k, j, idx = unit
    store, st, ter, scale = _S
    t0 = time.perf_counter()
    path, sig, mu = path_from_indices(store, np.array(idx), ter, st.model, st.gamma, st.plan_dom)
    w, bad, audit = [], [], []
    for name in POLICIES:
        for c0 in C0S:
            pol = make_policy(name, sig, mu, c0, st, scale)
            res = run_path(path, pol, c0, st.a, costs_for(name, st), scale, tax_on=st.tax_on)
            check_group(name, res.account.log if res.account else ())
            w.append(res.wealth_after_tax)
            bad.append(int(res.violation))
            if name == "P4":
                sol = pol.solves  # type: ignore[attr-defined]
                audit.append({"status": [s.status for s in sol], "found": [s.found for s in sol],
                              "gap": [abs(s.objective - s.bound) for s in sol],
                              "obj": [s.objective for s in sol],
                              "fallbacks": len(pol.fallbacks)})  # type: ignore[attr-defined]  # fmt: skip
    return {"k": k, "j": j, "w": w, "bad": bad, "p4": audit, "wall_s": time.perf_counter() - t0}


def run_units(store: BundleStore, st: Setting, todo: list[Unit], log: Path, workers: int) -> None:
    """Append each finished unit to `log`, skipping units already there; fail fast."""
    log.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["k"], r["j"]) for r in map(json.loads, log.read_text().splitlines())} \
        if log.exists() else set()  # fmt: skip
    todo = [u for u in todo if (u[0], u[1]) not in done]
    with (ProcessPoolExecutor(workers, initializer=_init, initargs=(store, st)) as ex,
          log.open("a", encoding="utf-8", newline="\n") as fh):  # fmt: skip
        futs = [ex.submit(job, u) for u in todo]
        try:
            for n, f in enumerate(as_completed(futs), 1):
                fh.write(json.dumps(f.result()) + "\n")
                fh.flush()
                print(f"unit saved ({n}/{len(todo)})", flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise


def gate(wall: list[float], workers: int) -> dict[str, Any]:
    """§6 (approximation): hours = units x mean wall s per unit / workers; > 72 h -> halve."""
    hours = {name: (b * m + m0) * float(np.mean(wall)) / workers / 3600
             for name, (b, m, m0) in (("full", FULL), ("half", HALF))}  # fmt: skip
    branch = "full" if hours["full"] <= GATE_HOURS else "half"
    return {
        "projected_hours": hours,
        "branch": branch,
        "budget": FULL if branch == "full" else HALF,
    }


def assemble(rows: list[dict[str, Any]], b: int, m: int, m0: int,
             ) -> tuple[list[np.ndarray], list[np.ndarray]]:  # fmt: skip
    """Per child: wealth (policy, C0, path) and violation counts (policy, C0) from the units;
    a unit's flat lists run over policies, then C0s (the loop order of `job`)."""
    by, shape = {(r["k"], r["j"]): r for r in rows}, (len(POLICIES), len(C0S))
    w, bad = [], []
    for k in range(b + 1):
        n = m if k else m0
        if any((k, j) not in by for j in range(n)):
            raise ValueError(f"child {k} has missing paths")
        w.append(np.array([by[k, j]["w"] for j in range(n)]).T.reshape(*shape, n))
        bad.append(np.array([by[k, j]["bad"] for j in range(n)]).sum(axis=0).reshape(shape))
    return w, bad


def summarize(w: list[np.ndarray], bad: list[np.ndarray], rows: list[dict[str, Any]]) -> dict:
    """§6: CEs; P4 - P0/P1/P2 with sigma over the B replicates, Delta +/- 1.96 sigma and the
    paired MC s.e. of the point estimate; D-008 solve quality per C0 over every unit."""

    def grid(x: np.ndarray) -> np.ndarray:
        return np.array([[certainty_equivalent(x[p, c], GAMMA) for c in range(len(C0S))]
                         for p in range(len(POLICIES))])  # fmt: skip

    pt, reps = grid(w[0]), np.array([grid(x) for x in w[1:]])
    out: dict[str, Any] = {"ce": pt.tolist(), "comparisons": {},
                           "zero_wealth_point": bad[0].tolist(),
                           "zero_wealth_reps": np.sum(bad[1:], axis=0).tolist(),
                           "quality": [p4_quality([r["p4"][c] for r in rows])
                                       for c in range(len(C0S))]}  # fmt: skip
    for name, (i, j) in COMPARISONS.items():
        est, se = pt[i] - pt[j], (reps[:, i] - reps[:, j]).std(axis=0, ddof=1)
        out["comparisons"][name] = {
            "delta": est.tolist(), "sigma": se.tolist(),
            "lower": (est - Z * se).tolist(), "upper": (est + Z * se).tolist(),
            "mc_se": [ce_diff_standard_error(w[0][i, c], w[0][j, c], GAMMA)
                      for c in range(len(C0S))]}  # fmt: skip
    return out


def log_rows(summ: dict[str, Any], prov: dict[str, Any]) -> None:
    """3 exploratory rows and 4 reported CE rows, before anything is written out or printed."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    rows = [("exploratory", name, "Delta|lower|upper",
             "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("delta", "lower", "upper")))
            for name, c in summ["comparisons"].items()]  # fmt: skip
    rows += [("reported", p, "CE", f(f"{v:.6g}" for v in summ["ce"][i]))
             for i, p in enumerate(POLICIES)]  # fmt: skip
    note = (f"secondary_runs.md §6; D-008 exploratory; nominal normal band, B = "
            f"{prov['budget'][0]}; grid C0 " + f(f"{c:g}" for c in C0S))  # fmt: skip
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for purpose, pol, metric, value in rows:
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["script_sha256"],
                         prov["data_snapshot_hash"], "6", "p4", purpose, "E:2012-01..2023-09",
                         "M5", pol, "p4", metric, value, str(len(COMPARISONS)), note])  # fmt: skip


def hardware() -> dict[str, Any]:
    return {"platform": platform.platform(), "cpu": platform.processor(),
            "logical_cpus": os.cpu_count()}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--block", choices=["K", "E"], default="K")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--budget", type=int, nargs=3, default=None, help="B M M0, smoke runs only")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sel = frozen()
    mb = float(sel["k_block_length"])
    scratch = a.out or Path("data/interim/phase6/smoke_p4")

    def sha(f: Path) -> str:
        return hashlib.sha256(f.read_bytes()).hexdigest()[:16]

    if a.profile:  # timing only: seed 0, 12 paths on K's actual block
        store, log = load_store("K"), scratch / "profile_units.jsonl"
        run_units(store, setting(sel), units(0, 0, 0, 12, len(store.months), mb, H), log,
                  a.workers)  # fmt: skip
        wall = [json.loads(x)["wall_s"] for x in log.read_text().splitlines()]
        dirty = "-dirty" if _git("status", "--porcelain") else ""
        res = {"git_hash": _git("rev-parse", "HEAD") + dirty, "workers": a.workers,
               "hardware": hardware(), "unit_wall_s": wall, **gate(wall, a.workers)}  # fmt: skip
        PROFILE.write_text(yaml.safe_dump(res, sort_keys=False), "utf-8", newline="\n")
        print(yaml.safe_dump({k: res[k] for k in ("projected_hours", "branch")}))
        return
    if a.block == "E":
        if (a.budget or a.out or _git("status", "--porcelain", "--", ".", *RUN_OUTPUTS)
                or _git("ls-files", str(PROFILE)) == ""):  # fmt: skip
            raise SystemExit("an E run needs a clean tree, the committed profile and its budget")
        b, m, m0 = yaml.safe_load(PROFILE.read_text("utf-8"))["budget"]
        out = Path("data/interim/phase6/p4")
    else:
        (b, m, m0), out = a.budget or (2, 1, 1), scratch
    store, log = load_store(a.block), out / "units.jsonl"
    run_units(store, setting(sel), units(SEED, b, m, m0, len(store.months), mb, H), log,
              a.workers)  # fmt: skip
    rows = sorted((json.loads(x) for x in log.read_text().splitlines()),
                  key=lambda r: (r["k"], r["j"]))  # fmt: skip
    w, bad = assemble(rows, b, m, m0)
    summ = summarize(w, bad, rows)
    wealth = json.dumps([(r["k"], r["j"], r["w"]) for r in rows]).encode()
    prov = {"git_hash": _git("rev-parse", "HEAD"), "script_sha256": sha(Path(__file__)),
            "freeze_sha256": sha(Path("config/experiments/phase6_selected.yaml")),
            "data_snapshot_hash": sha(Path("config/data_snapshot.yaml")),
            "units_sha256": hashlib.sha256(wealth).hexdigest()[:16], "budget": [b, m, m0],
            "workers": a.workers, "hardware": hardware()}  # fmt: skip
    if a.block == "E":
        log_rows(summ, prov)  # rule 7: before anything is written out or printed
    doc = {"spec": "docs/math/secondary_runs.md §6 (D-008, exploratory)", "block": a.block,
           "provenance": prov, "ce_gamma": GAMMA, "c0": C0S, "policies": POLICIES,
           "band": f"Delta +/- {Z} sigma, nominal normal approx., B = {b}", **summ}  # fmt: skip
    dest = RESULT if a.block == "E" else out / "p4_summary.yaml"
    dest.write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8", newline="\n")
    print(f"p4 {a.block}: {b * m + m0} units, sha {prov['units_sha256']}, written to {dest}")


if __name__ == "__main__":
    main()
