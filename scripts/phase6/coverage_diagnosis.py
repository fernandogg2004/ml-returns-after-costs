"""Diagnosis of the coverage study (docs/math/coverage_diagnosis.md §3: D0-D3).

Frozen world, policies, grid and seeds of coverage_study.py; no estimator is changed.
  D0  histories 0..11 rerun with their original seed children: est/lower/upper must equal the
      committed coverage_histories.jsonl rows exactly (checked only at the study's budget).
  D1  fresh-month paths from a new root seed, split into disjoint groups of M in {100, 500,
      2000}: bias against the committed 1e5-path truth, sd, and the largest path's share of
      sum W^{1-gamma}.
  D2  all B replicate Deltas kept; for the first `repeat` replicates the inner step is rerun on
      the same pseudo-history with an independent inner seed -> paired inner MC variance.
  D3  one extra point estimate per history on `m0big` fresh paths of the actual history.
Output: experiments/phase6/diagnosis.yaml (+ diagnosis_histories.jsonl), 2 validation rows.
Run:  python scripts/phase6/coverage_diagnosis.py [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import coverage_study as cs

from project.evaluation.bands import sup_t_band
from project.evaluation.bootstrap import stationary_indices
from project.evaluation.diagnostics import paired_mc_variance
from project.evaluation.harness import index_paths, run, wealth
from project.simulator.tax import load_scale

ROOT = 20261122  # new root seed: D1 paths, D2 second inner draws, D3 paths


def diag_history(args: tuple[int, int, int, int, int, int, int]) -> dict[str, object]:
    r, n_hist, b, m, m0, repeat, m0big = args
    store, block, run_seed = cs.setup(np.random.SeedSequence(cs.SEED).spawn(2)[1].spawn(200)[r])
    ter, scale, t = dict.fromkeys(store.daily.columns, 0.0), load_scale(), len(store.months)
    pol, c0s, st, h = cs.POLICIES, cs.C0S, cs.SETTING, cs.H
    out = run(store, pol, c0s, st, ter, scale, block, run_seed, b, m, m0)
    est = cs.deltas(out["point_wealth"])
    reps = np.array([cs.deltas(w) for w in out["rep_wealth"]])
    band = sup_t_band(est, reps, 0.05)
    extra = np.random.SeedSequence(ROOT).spawn(3)
    run_kids = np.random.SeedSequence(run_seed).spawn(b + 1)  # harness.run: kids[k + 1] = rep k
    second = []
    for k, kid in enumerate(extra[1].spawn(n_hist)[r].spawn(repeat)):
        rng = np.random.default_rng(run_kids[k + 1])
        hist = stationary_indices(t, block, 1, rng)[0]  # the same pseudo-history as replicate k
        orig = hist[stationary_indices(t, block, m, rng)[:, :h]]
        assert np.array_equal(orig, index_paths(np.random.default_rng(run_kids[k + 1]), t,
                                                block, m, h, True))  # fmt: skip
        inner = stationary_indices(t, block, m, np.random.default_rng(kid))[:, :h]
        second.append(cs.deltas(wealth(store, hist[inner], pol, c0s, st, ter, scale)[0]))
    paths = index_paths(np.random.default_rng(extra[2].spawn(n_hist)[r]), t, block, m0big, h,
                        False)  # fmt: skip
    return {
        "r": r,
        "block": block,
        "est": est.tolist(),
        "lower": band.lower.tolist(),
        "upper": band.upper.tolist(),
        "reps": reps.tolist(),
        "v_mc": paired_mc_variance(reps[:repeat], np.array(second)).tolist(),
        "est_big": cs.deltas(wealth(store, paths, pol, c0s, st, ter, scale)[0]).tolist(),
    }


def d1(tw: np.ndarray, truth: np.ndarray) -> dict[int, dict[str, list[float]]]:
    """tw[policy, c0, path] -> per group size M: bias vs truth (s.e.), sd, max-path share."""
    out = {}
    for m in (100, 500, 2000):
        g = tw.shape[-1] // m
        if g < 2:  # too few groups for an s.d. (smoke runs only)
            continue
        grp = tw[..., : g * m].reshape(*tw.shape[:2], g, m)
        d = np.array([cs.deltas(grp[:, :, i]) for i in range(g)])
        z = (1 - cs.GAMMA) * np.log(grp)
        share = 1 / np.exp(z - z.max(axis=-1, keepdims=True)).sum(axis=-1)  # (policy, c0, g)
        out[m] = {
            "groups": [float(g)],
            "bias": (d.mean(0) - truth).tolist(),
            "bias_se": (d.std(0, ddof=1) / np.sqrt(g)).tolist(),
            "sd": d.std(0, ddof=1).tolist(),
            "max_share_P0": share[0].mean(-1).tolist(),
            "max_share_P2": share[1].mean(-1).tolist(),
        }
    return out


def _fmt(xs: Sequence[float] | np.ndarray) -> str:
    """One value per C0, for the log's metric_value column."""
    return ";".join(f"{x:.4g}" for x in xs)


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = {"hist": 12, "d1": 20_000, "b": 100, "m": 100, "m0": 500, "repeat": 20,
                "m0big": 2000, "workers": 12}  # fmt: skip
    for name, default in defaults.items():
        ap.add_argument(f"--{name}", type=int, default=default)
    ap.add_argument("--out", type=Path, default=cs.OUT)
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dirty = "-dirty" if cs._git("status", "--porcelain") else ""
    git_hash = cs._git("rev-parse", "HEAD") + dirty
    truth = np.array(yaml.safe_load((cs.OUT / "coverage.yaml").read_text("utf-8"))["truth_delta"])
    kids = np.random.SeedSequence(ROOT).spawn(3)[0].spawn(a.workers * 4)
    sizes = np.full(len(kids), a.d1 // len(kids))
    sizes[: a.d1 % len(kids)] += 1
    jobs = [(r, a.hist, a.b, a.m, a.m0, a.repeat, a.m0big) for r in range(a.hist)]
    with ProcessPoolExecutor(a.workers) as ex:
        chunks = list(ex.map(cs.truth_chunk, zip(kids, sizes.tolist(), strict=True)))
        rows = list(ex.map(diag_history, jobs))
    tw = np.concatenate(chunks, axis=-1)
    with (a.out / "diagnosis_histories.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in rows)
    d0 = None  # D0 only at the study's budget, where the rows must reproduce exactly
    if (a.b, a.m, a.m0) == (100, 100, 500):
        lines = (cs.OUT / "coverage_histories.jsonl").read_text().splitlines()
        ref = {x["r"]: x for x in map(json.loads, lines)}
        keys = ("est", "lower", "upper")
        d0 = all(json.loads(json.dumps(x[k])) == ref[x["r"]][k] for x in rows for k in keys)
    sig2 = np.array([np.var(np.array(x["reps"]), axis=0, ddof=1) for x in rows])
    vmc = np.array([x["v_mc"] for x in rows])
    big = np.array([x["est_big"] for x in rows]) - truth
    n = len(rows)
    share = vmc / sig2
    by_m = d1(tw, truth)
    summary = {
        "provenance": {"git_hash": git_hash},
        "args": {k: str(val) for k, val in vars(a).items()},
        "d0_reproduced": d0,
        "d1": by_m,
        "d2": {
            "sigma2_rep": sig2.mean(0).tolist(),
            "v_mc": vmc.mean(0).tolist(),
            "v_share": share.mean(0).tolist(),
            "v_share_se": (share.std(0, ddof=1) / np.sqrt(n)).tolist(),
        },
        "d3": {
            "bias_m0big": big.mean(0).tolist(),
            "bias_m0big_se": (big.std(0, ddof=1) / np.sqrt(n)).tolist(),
        },
    }
    text = yaml.safe_dump(summary, sort_keys=False)
    (a.out / "diagnosis.yaml").write_text(text, "utf-8", newline="\n")
    d1_value = _fmt(by_m.get(500, {}).get("bias", [])) + "|" + _fmt(by_m[100]["sd"])
    metrics = [
        ("diagnosis-D1", "bias_M500|sd_M100", d1_value),
        ("diagnosis-D2D3", "v_share|bias_m0big", _fmt(share.mean(0)) + "|" + _fmt(big.mean(0))),
    ]
    if not a.no_log:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            for scen, name, value in metrics:
                csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, git_hash, "", "synthetic",
                    "6", "", "validation", "synthetic", "World()", "P2-P0", scen, name, value,
                    "1", "coverage_diagnosis.md §3"])  # fmt: skip
    print({k: val for k, val in summary.items() if k != "provenance"})


if __name__ == "__main__":
    main()
