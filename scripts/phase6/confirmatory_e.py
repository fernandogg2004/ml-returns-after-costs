"""6(h2): the confirmatory run on E (docs/math/evaluation.md §6.3; H4 and H5 under D-008).

P0-P3 on common paths, the 10-point C0 grid, primary configuration with S1 costs (P0 pays s_P0,
§6.2), P3 delta and the K block length from the freeze file. Seed layout of harness.run: child 0
is the point estimate (actual block, M0 paths), child k + 1 is outer replicate k (M paths).
  --profile   §4 compute gate on K only: CPU time of 12 jobs x 20 paths -> profile_e.yaml
  --block K   smoke run (structure only); never logged, outputs to the scratch folder --out
  --block E   the logged run: needs the committed freeze file and a profile whose gate allows B
Per-job wealth goes to <out>/job_<k>.npz as each job finishes, so the run resumes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from coverage_study import _git

from project.evaluation import harness
from project.evaluation.bands import breakeven_sets, crossing_shares, pointwise_crit, sup_t_band
from project.evaluation.harness import RunState, Setting
from project.evaluation.load import load_store, scenario_costs, ter_map
from project.evaluation.utility import (
    ce_diff_standard_error,
    ce_standard_error,
    certainty_equivalent,
)
from project.simulator.tax import load_scale

SEED, GAMMA, A, H = 20261120, 5.0, 100.0, 120
C0S = [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0, 50000.0]
POLICIES = ["P0", "P1", "P2", "P3"]
# name: (policy a, policy b, alpha, hypothesis, n_configs_in_family)  -- §5 and D-008
COMPARISONS = {"P2-P0": (2, 0, 0.025, "H4", 2), "P3-P0": (3, 0, 0.025, "H4", 2),
               "P3-P1": (3, 1, 0.05, "H5", 1)}  # fmt: skip
FREEZE, OUT = Path("config/experiments/phase6_selected.yaml"), Path("experiments/phase6")
GATE_SECONDS = 7 * 86400


def frozen() -> dict[str, Any]:
    """The freeze file, only if it is committed and unmodified (§6.3)."""
    if _git("ls-files", str(FREEZE)) == "" or _git("status", "--porcelain", str(FREEZE)):
        raise SystemExit(f"{FREEZE} must be committed and unmodified")
    out: dict[str, Any] = yaml.safe_load(FREEZE.read_text("utf-8"))
    return out


def state(block: str, sel: dict[str, Any]) -> RunState:
    costs, s_p0 = scenario_costs("S1")
    st = Setting(gamma=GAMMA, model="M5", a=A, horizon=H, costs=costs, p0_half_spread=s_p0,
                 params={"P3": {"delta": sel["P3"]["delta"]}})  # fmt: skip
    store = load_store(block)
    return RunState(store, st, POLICIES, C0S, ter_map(store.industries), load_scale(),
                    float(sel["k_block_length"]))  # fmt: skip


def seed_jobs(seed: int, b: int, m: int, m0: int) -> list[tuple[np.random.SeedSequence, bool, int]]:
    kids = np.random.SeedSequence(seed).spawn(b + 1)  # = harness.run
    return [(kids[0], False, m0)] + [(k, True, m) for k in kids[1:]]


def _timed(job: tuple[np.random.SeedSequence, bool, int]) -> float:
    t = time.process_time()
    harness._replicate(job)
    return time.process_time() - t


def run_jobs(st: RunState, jobs: list[Any], out: Path, workers: int) -> None:
    """Each job's (wealth, violations) to out/job_<k>.npz as it completes; skip existing files."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(k, j) for k, j in enumerate(jobs) if not (out / f"job_{k}.npz").exists()]
    if workers == 1:
        harness._init(st)
        for k, j in todo:
            np.savez(out / f"job_{k}.npz", *harness._replicate(j))
        return
    with ProcessPoolExecutor(workers, initializer=harness._init, initargs=(st,)) as ex:
        futs = {ex.submit(harness._replicate, j): k for k, j in todo}
        try:
            for n, f in enumerate(as_completed(futs), 1):
                np.savez(out / f"job_{futs[f]}.npz", *f.result())
                print(f"job {futs[f]} saved ({n}/{len(todo)})", flush=True)
        except BaseException:  # fail fast: without this, leaving `with` runs every queued job
            ex.shutdown(wait=False, cancel_futures=True)
            raise


def assemble(out: Path, n: int) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """Wealth and violations per job (job 0 = point) and one SHA-256 over all job files."""
    w, bad, h = [], [], hashlib.sha256()
    for k in range(n):
        f = out / f"job_{k}.npz"
        h.update(f.read_bytes())
        with np.load(f) as z:
            w.append(z["arr_0"])
            bad.append(z["arr_1"])
    return w, bad, h.hexdigest()[:16]


def ce_grid(w: np.ndarray) -> np.ndarray:
    return np.array([[certainty_equivalent(w[p, c], GAMMA) for c in range(len(C0S))]
                     for p in range(len(POLICIES))])  # fmt: skip


def summarize(w: list[np.ndarray], bad: list[np.ndarray]) -> tuple[dict[str, Any], np.ndarray]:
    """§6.3 estimates and §5 bands from the point wealth w[0] and the replicates w[1:]."""
    pt, reps = ce_grid(w[0]), np.array([ce_grid(x) for x in w[1:]])  # (pol, c0), (b, pol, c0)
    pw = w[0]
    out: dict[str, Any] = {
        "c0": C0S, "policies": POLICIES, "ce": pt.tolist(),
        "ce_se": [[ce_standard_error(pw[p, c], GAMMA) for c in range(len(C0S))]
                  for p in range(len(POLICIES))],
        "zero_wealth_point": np.asarray(bad[0]).tolist(),
        "zero_wealth_reps": np.sum(bad[1:], axis=0).tolist(), "comparisons": {},
    }  # fmt: skip
    paid = np.array(C0S) + H * A
    for name, (i, j, alpha, hyp, _) in COMPARISONS.items():
        est, d = pt[i] - pt[j], reps[:, i] - reps[:, j]
        band = sup_t_band(est, d, alpha)
        inner, outer = breakeven_sets(band)
        mc = [ce_diff_standard_error(pw[i, c], pw[j, c], GAMMA) for c in range(len(C0S))]
        out["comparisons"][name] = {
            "hypothesis": hyp, "alpha": alpha, "delta": est.tolist(), "sigma": band.se.tolist(),
            "lower": band.lower.tolist(), "upper": band.upper.tolist(), "crit": band.crit,
            "excluded": band.excluded.tolist(), "mc_se": mc,
            "pointwise_crit_95": pointwise_crit(est, d, 0.05).tolist(),
            "breakeven_inner": inner.tolist(), "breakeven_outer": outer.tolist(),
            "crossings": crossing_shares(d), "delta_over_c0": (est / np.array(C0S)).tolist(),
            "delta_over_paid": (est / paid).tolist(),
        }  # fmt: skip
    return out, reps


def log_rows(summ: dict[str, Any], prov: dict[str, str]) -> None:
    """3 confirmatory rows (H4 x 2, H5) and 4 reported CE rows, before anything is printed."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    rows = [(c["hypothesis"], "confirmatory", name, "Delta|lower|upper",
             "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("delta", "lower", "upper")),
             str(COMPARISONS[name][4])) for name, c in summ["comparisons"].items()]  # fmt: skip
    rows += [("", "reported", p, "CE", f(f"{v:.6g}" for v in summ["ce"][i]), "")
             for i, p in enumerate(POLICIES)]  # fmt: skip
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        for hyp, purpose, pol, metric, value, n in rows:
            csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"],
                prov["config_hash"], prov["data_snapshot_hash"], "6", hyp, purpose,
                "E:2012-01..2023-09", "M5", pol, "primary S1", metric, value, n,
                "evaluation.md §6.3; grid C0 " + f(f"{c:g}" for c in C0S)])  # fmt: skip


def profile(sel: dict[str, Any], workers: int, b: int, m: int, m0: int) -> dict[str, Any]:
    """§4 compute gate on K: CPU seconds per (path, C0) for P0-P3 together -> projection, B."""
    st = state("K", sel)
    jobs = [(k, False, 20) for k in np.random.SeedSequence(0).spawn(12)]  # timing only
    with ProcessPoolExecutor(workers, initializer=harness._init, initargs=(st,)) as ex:
        cpu = list(ex.map(_timed, jobs))
    tbar = sum(cpu) / (12 * 20 * len(C0S))
    proj = max(m0 * len(C0S) * tbar, (b * m + m0) * len(C0S) * tbar / workers)
    gate_b = b if proj <= GATE_SECONDS else 250
    return {"tbar_cpu_s": tbar, "job_cpu_s": cpu, "workers": workers,
            "projected_days": proj / 86400, "b_gate": gate_b}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    for k, v in {"b": 500, "m": 200, "m0": 2000, "workers": 12}.items():
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--block", choices=["K", "E"], default="K")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sel, dirty = frozen(), _git("status", "--porcelain")

    def sha(f: Path) -> str:
        return hashlib.sha256(f.read_bytes()).hexdigest()[:16]

    prov = {"git_hash": _git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
            "config_hash": sha(Path(__file__)), "freeze_sha256": sha(FREEZE),
            "data_snapshot_hash": sha(Path("config/data_snapshot.yaml"))}  # fmt: skip
    if a.profile:
        res = {"provenance": prov, **profile(sel, a.workers, a.b, a.m, a.m0)}
        (OUT / "profile_e.yaml").write_text(yaml.safe_dump(res, sort_keys=False), "utf-8")
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([uuid.uuid4().hex[:12], datetime.now(UTC).isoformat(
                timespec="seconds"), prov["git_hash"], prov["config_hash"],
                prov["data_snapshot_hash"], "6", "", "profiling", "K:2000-02..2011-12", "M5",
                "P0-P3", "compute gate", "tbar_cpu_s|projected_days|b_gate",
                f"{res['tbar_cpu_s']:.4g}|{res['projected_days']:.3g}|{res['b_gate']}", "",
                "evaluation.md §4 gate, §6.3"])  # fmt: skip
        print(yaml.safe_dump(res, sort_keys=False))
        return
    if a.block == "E":  # the logged run: clean tree, prereg budget, gate passed and committed
        gfile = OUT / "profile_e.yaml"
        if dirty or not gfile.exists() or (a.m, a.m0) != (200, 2000):
            raise SystemExit("E run needs a clean tree, a committed profile, M=200 and M0=2000")
        if a.b != yaml.safe_load(gfile.read_text("utf-8"))["b_gate"]:
            raise SystemExit("B differs from the compute gate's B (record the deviation first)")
    out = a.out or Path(f"data/interim/phase6/{'confirmatory' if a.block == 'E' else 'smoke_K'}")
    jobs = seed_jobs(SEED, a.b, a.m, a.m0)
    run_jobs(state(a.block, sel), jobs, out, a.workers)
    w, bad, digest = assemble(out, len(jobs))
    summ, reps = summarize(w, bad)
    summ = {"provenance": prov | {"jobs_sha256": digest}, "block": a.block,
            "args": {k: str(v) for k, v in vars(a).items()}, **summ}  # fmt: skip
    dest = OUT if a.block == "E" else out
    if a.block == "E":
        log_rows(summ, prov)  # rule 7: logged before anything is written out or printed
    ce = np.concatenate([np.asarray(summ["ce"])[None], reps])  # job 0 = point estimate
    idx = pd.MultiIndex.from_product([range(len(ce)), POLICIES, C0S], names=["job", "policy", "c0"])
    pd.DataFrame({"ce": ce.ravel()}, idx).reset_index().to_parquet(dest / "confirmatory_ce.parquet")
    (dest / "confirmatory.yaml").write_text(yaml.safe_dump(summ, sort_keys=False), "utf-8",
                                            newline="\n")  # fmt: skip
    print(yaml.safe_dump(summ["comparisons"], sort_keys=False))


if __name__ == "__main__":
    main()
