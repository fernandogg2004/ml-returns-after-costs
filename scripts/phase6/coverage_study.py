"""Coverage study of the two-level bootstrap + sup-t band (docs/math/evaluation.md §9.4).

Synthetic world (evaluation/synthetic.py, fixed parameters), pair P2 vs P0, C0 in {100, 2,500,
50,000}, F = 1, F_plan = 0, s = 0.001, tax on, gamma = 5, horizon `--horizon` months (default
120; D-009 runs 24 with `--seed 20261124`, coverage_diagnosis.md §9).
  1. Truth: Delta(C0) = CE(P2) - CE(P0) on `--truth` paths, each of `--horizon` fresh i.i.d.
     months (exact draws from the world's law; MC s.e. reported).
  2. For each of `--histories` synthetic histories of 141 months: block length by the
     evaluation.md §4 rule (larger Politis-White value of the market and active returns),
     point estimate on M0 paths, B outer replicates of M paths, sup-t band at level 0.95 over the
     3 grid points; record whether it covers the true Delta at all 3 points.
Acceptance (pre-specified): coverage >= 0.95 - 2 * MC s.e. (about 0.92). Failure: stop and report.
Results per history are appended to experiments/phase6/coverage_histories.jsonl, so a long run
resumes where it stopped; the summary goes to experiments/phase6/coverage.yaml and one
`validation` row to experiments/log.csv.

Run:  python scripts/phase6/coverage_study.py [--histories 200 --b 100 --m 100 --m0 500
      --truth 100000 --workers 12 --horizon 120 --seed 20261121]  (H != 120 -> OUT/h<H>/)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from project.evaluation.bands import sup_t_band
from project.evaluation.blocklength import block_length
from project.evaluation.bundles import BundleStore
from project.evaluation.harness import Setting, run, wealth
from project.evaluation.synthetic import World
from project.evaluation.utility import ce_standard_error, certainty_equivalent
from project.simulator.engine import Costs
from project.simulator.tax import load_scale

OUT = Path("experiments/phase6")
WORLD, POLICIES, C0S, GAMMA, H, T = World(), ["P0", "P2"], [100.0, 2500.0, 50000.0], 5.0, 120, 141
SETTING = Setting(gamma=GAMMA, horizon=H, costs=Costs(1.0, 0.0, 0.001))
SEED = 20261121


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def deltas(w: np.ndarray) -> np.ndarray:
    """w[policy, c0, path] -> CE(P2) - CE(P0) per C0."""
    return np.array(
        [
            certainty_equivalent(w[1, c], GAMMA) - certainty_equivalent(w[0, c], GAMMA)
            for c in range(len(C0S))
        ]
    )


def truth_chunk(args: tuple[np.random.SeedSequence, int], h: int = H) -> np.ndarray:
    """n fresh-month paths of h months -> wealth (policy, c0, n)."""
    seed, n = args
    rng, scale, st = np.random.default_rng(seed), load_scale(), replace(SETTING, horizon=h)
    out = []
    for _ in range(n):
        store = WORLD.draw(rng, h)
        ter = dict.fromkeys(store.daily.columns, 0.0)
        out.append(wealth(store, np.arange(h)[None], POLICIES, C0S, st, ter, scale)[0][:, :, 0])
    return np.stack(out, axis=-1)  # (policy, c0, n)


def setup(seed: np.random.SeedSequence) -> tuple[BundleStore, float, int]:
    """History r's store, mean block length (evaluation.md §4 rule) and harness seed."""
    gen = np.random.default_rng(seed)
    store = WORLD.draw(gen, T)
    mon = (1 + store.daily).groupby(pd.DatetimeIndex(store.daily.index).to_period("M")).prod() - 1
    mkt = mon["_MKT"].to_numpy()
    active = (store.w_star[("M5", GAMMA)] * mon[store.industries].to_numpy()).sum(axis=1) - mkt
    block = max(1.0, round(max(block_length(mkt), block_length(active))))
    return store, block, int(gen.integers(2**31))


def history(args: tuple[int, np.random.SeedSequence, int, int, int, int]) -> dict[str, object]:
    r, seed, b, m, m0, h = args
    store, block, run_seed = setup(seed)
    ter = dict.fromkeys(store.daily.columns, 0.0)
    st = replace(SETTING, horizon=h)
    out = run(store, POLICIES, C0S, st, ter, load_scale(), block, run_seed, b, m, m0)
    est = deltas(out["point_wealth"])
    reps = np.array([deltas(w) for w in out["rep_wealth"]])
    band = sup_t_band(est, reps, 0.05)
    return {
        "r": r,
        "block": block,
        "est": est.tolist(),
        "lower": band.lower.tolist(),
        "upper": band.upper.tolist(),
        "violations": int(out["point_violations"].sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for k, v in {
        "histories": 200,
        "b": 100,
        "m": 100,
        "m0": 500,
        "truth": 100_000,
        "workers": 12,
        "horizon": H,  # coverage_diagnosis.md §9: 24 for D-009
        "seed": SEED,  # D-009 run: 20261124
    }.items():
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--out", type=Path, default=None)  # e.g. a scratch dir for smoke tests
    ap.add_argument("--no-log", action="store_true")  # smoke tests: no experiments/log.csv row
    a = ap.parse_args()
    # never resume into (or overwrite) the committed H = 120 files with another horizon
    a.out = out_dir = a.out or (OUT if a.horizon == H else OUT / f"h{a.horizon}")
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = {
        "git_hash": _git("rev-parse", "HEAD") + ("-dirty" if _git("status", "--porcelain") else ""),
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }
    kids = np.random.SeedSequence(a.seed).spawn(2)
    truth_kids = kids[0].spawn(a.workers * 4)
    sizes = np.full(len(truth_kids), a.truth // len(truth_kids))
    sizes[: a.truth % len(truth_kids)] += 1
    with ProcessPoolExecutor(a.workers) as ex:
        tw = np.concatenate(
            list(
                ex.map(
                    partial(truth_chunk, h=a.horizon), zip(truth_kids, sizes.tolist(), strict=True)
                )
            ),
            axis=-1,
        )
    truth = deltas(tw)
    truth_se = [
        float(np.hypot(ce_standard_error(tw[1, c], GAMMA), ce_standard_error(tw[0, c], GAMMA)))
        for c in range(len(C0S))
    ]
    log = out_dir / "coverage_histories.jsonl"
    done = {json.loads(x)["r"] for x in log.read_text().splitlines()} if log.exists() else set()
    hist_kids = kids[1].spawn(a.histories)
    jobs = [
        (r, hist_kids[r], a.b, a.m, a.m0, a.horizon) for r in range(a.histories) if r not in done
    ]
    with ProcessPoolExecutor(a.workers) as ex, log.open("a", encoding="utf-8") as fh:
        for res in ex.map(history, jobs):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
    rows = [json.loads(x) for x in log.read_text().splitlines()][: a.histories]
    cover = np.array(
        [
            all(lo <= t <= up for lo, t, up in zip(r["lower"], truth, r["upper"], strict=True))
            for r in rows
        ]
    )
    est = np.array([r["est"] for r in rows])  # (history, c0)
    cov, se = float(cover.mean()), float(np.sqrt(0.95 * 0.05 / len(rows)))
    summary = {
        "provenance": prov,
        "args": {k: str(v) for k, v in vars(a).items()},
        "truth_delta": truth.tolist(),
        "truth_se": truth_se,
        "coverage": cov,
        "mc_se": se,
        "threshold": 0.95 - 2 * se,
        "pass": cov >= 0.95 - 2 * se,
        "median_block": float(np.median([r["block"] for r in rows])),
        "mean_band_width": np.mean(
            [np.subtract(r["upper"], r["lower"]) for r in rows], axis=0
        ).tolist(),
        # coverage_diagnosis.md §9, no pass/fail role: power-like share and point-estimate bias
        "exclude_zero_share": np.mean(
            [(np.array(r["lower"]) > 0) | (np.array(r["upper"]) < 0) for r in rows], axis=0
        ).tolist(),
        "bias": (est.mean(0) - truth).tolist(),
        "bias_se": np.hypot(est.std(0, ddof=1) / np.sqrt(len(rows)), truth_se).tolist(),
        "est_sd": est.std(0, ddof=1).tolist(),
    }
    (out_dir / "coverage.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False), "utf-8", newline="\n"
    )
    row = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **prov,
        "data_snapshot_hash": "synthetic",
        "phase": "6",
        "hypothesis": "",
        "purpose": "validation",
        "sample_block": "synthetic",
        "model": "World()",
        "policy": "P2-P0",
        "scenario": "coverage" if a.horizon == H else f"coverage-H{a.horizon}",
        "metric_name": "coverage|threshold",
        "metric_value": f"{cov:.4f}|{0.95 - 2 * se:.4f}",
        "n_configs_in_family": "1",
        "notes": "evaluation.md §9.4 acceptance test"
        + ("" if a.horizon == H else "; D-009, coverage_diagnosis.md §9"),
    }
    if not a.no_log:
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, list(row)).writerow(row)
    print({k: v for k, v in summary.items() if k != "provenance"})


if __name__ == "__main__":
    main()
