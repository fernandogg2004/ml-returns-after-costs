"""D4: do the bootstrap over-dispersion and the bias scale with H/T? (coverage_diagnosis.md §7).

World, policies, grid, gamma, T = 141 and the block rule are those of coverage_study.py; only
the horizon H varies. Fresh histories from root seed ROOT (not the study's).
  truth   1e5 fresh-month paths per new H (H = 120 reuses the committed truth)
  point   200 histories x 2 independent estimates of `half` paths: Delta-hat, paired MC variance
  boot    the first 12 histories: B replicates of M paths + `repeat` same-h* repeats (as D2)
Output: experiments/phase6/horizon.yaml (+ horizon_histories.jsonl), one validation row/H.
Run:  python scripts/phase6/horizon_diagnosis.py [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import coverage_study as cs

from project.evaluation.bootstrap import stationary_indices
from project.evaluation.diagnostics import paired_mc_variance
from project.evaluation.harness import index_paths, run, wealth
from project.simulator.tax import load_scale

ROOT, HS = 20261123, (24, 60, 120)
TREE = np.random.SeedSequence(ROOT).spawn(4)  # truth, histories, point inner, boot inner


def _hist(r: int) -> np.random.SeedSequence:
    return TREE[1].spawn(200)[r]


def truth_job(seed: np.random.SeedSequence, n: int, h: int) -> np.ndarray:
    rng, scale, st = np.random.default_rng(seed), load_scale(), replace(cs.SETTING, horizon=h)
    out = []
    for _ in range(n):
        store = cs.WORLD.draw(rng, h)
        ter = dict.fromkeys(store.daily.columns, 0.0)
        out.append(wealth(store, np.arange(h)[None], cs.POLICIES, cs.C0S, st, ter, scale)[0])
    return np.concatenate(out, axis=-1)  # (policy, c0, n)


def point_job(r: int, half: int) -> dict[str, Any]:
    """Two independent `half`-path point estimates per H on history r's actual block."""
    store, block, _ = cs.setup(_hist(r))
    ter, scale, t = dict.fromkeys(store.daily.columns, 0.0), load_scale(), len(store.months)
    res: dict[str, Any] = {"r": r, "block": block}
    for i, h in enumerate(HS):
        st = replace(cs.SETTING, horizon=h)
        pair = []
        for kid in TREE[2].spawn(len(HS))[i].spawn(200)[r].spawn(2):
            paths = index_paths(np.random.default_rng(kid), t, block, half, h, False)
            pair.append(cs.deltas(wealth(store, paths, cs.POLICIES, cs.C0S, st, ter, scale)[0]))
        res[str(h)] = [p.tolist() for p in pair]
    return res


def boot_job(r: int, hi: int, b: int, m: int, repeat: int) -> dict[str, Any]:
    """sigma-hat^2 over B replicates and the paired inner variance on `repeat` of them."""
    h = HS[hi]
    store, block, _ = cs.setup(_hist(r))
    ter, scale, t = dict.fromkeys(store.daily.columns, 0.0), load_scale(), len(store.months)
    st = replace(cs.SETTING, horizon=h)
    node = TREE[3].spawn(len(HS))[hi].spawn(12)[r]
    seed = int(node.generate_state(1)[0])
    out = run(store, cs.POLICIES, cs.C0S, st, ter, scale, block, seed, b, m, 1)
    reps = np.array([cs.deltas(w) for w in out["rep_wealth"]])
    run_kids = np.random.SeedSequence(seed).spawn(b + 1)  # harness.run: kids[k + 1] = rep k
    second = []
    for k, kid in enumerate(node.spawn(repeat)):
        rng = np.random.default_rng(run_kids[k + 1])
        hist = stationary_indices(t, block, 1, rng)[0]  # replicate k's pseudo-history
        orig = hist[stationary_indices(t, block, m, rng)[:, :h]]
        assert np.array_equal(orig, index_paths(np.random.default_rng(run_kids[k + 1]), t,
                                                block, m, h, True))  # fmt: skip
        inner = stationary_indices(t, block, m, np.random.default_rng(kid))[:, :h]
        second.append(cs.deltas(wealth(store, hist[inner], cs.POLICIES, cs.C0S, st, ter,
                                       scale)[0]))  # fmt: skip
    v = paired_mc_variance(reps[:repeat], np.array(second))
    return {"r": r, "h": h, "sigma2": np.var(reps, axis=0, ddof=1).tolist(), "v": v.tolist()}


JOBS: dict[str, Callable[..., Any]] = {"truth": truth_job, "point": point_job, "boot": boot_job}


def dispatch(job: tuple[str, tuple[Any, ...]]) -> Any:
    kind, args = job
    return JOBS[kind](*args)


Rows = list[dict[str, Any]]


def summarize(points: Rows, boots: Rows, h: int, truth: np.ndarray, truth_se: np.ndarray,
              draws: int = 2000) -> dict[str, Any]:  # fmt: skip
    e = np.array([p[str(h)] for p in points])  # (hist, 2, c0)
    est, v_half = e.mean(axis=1), 0.5 * (e[:, 0] - e[:, 1]) ** 2
    bt = [x for x in boots if x["h"] == h]
    s2b, vb = np.array([x["sigma2"] for x in bt]), np.array([x["v"] for x in bt])

    def stats(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        # a variance estimated by subtraction can be <= 0 by noise: NaN, never clamped
        s2, s2_star = est[i].var(0, ddof=1) - v_half[i].mean(0) / 2, (s2b[j] - vb[j]).mean(0)
        s = np.sqrt(np.where(s2 > 0, s2, np.nan))
        s_star = np.sqrt(np.where(s2_star > 0, s2_star, np.nan))
        return np.array([s, s_star, s_star / s, (est[i].mean(0) - truth) / s])

    rng = np.random.default_rng(0)
    full = stats(np.arange(len(est)), np.arange(len(bt)))
    reps = np.array([stats(rng.integers(0, len(est), len(est)), rng.integers(0, len(bt), len(bt)))
                     for _ in range(draws)])  # fmt: skip
    se = np.nanstd(reps, axis=0, ddof=1)  # NaN draws (variance <= 0) are dropped and reported
    out_nan = np.isnan(reps).mean(axis=0)
    bias_se = np.hypot(est.std(0, ddof=1) / np.sqrt(len(est)), truth_se)
    names = ("s", "s_star", "ratio", "bias_over_s")
    out = {n: full[k].tolist() for k, n in enumerate(names)}
    out |= {f"{n}_se": se[k].tolist() for k, n in enumerate(names)}
    out |= {f"{n}_nan_share": out_nan[k].tolist() for k, n in enumerate(names)}
    out |= {"truth": truth.tolist(), "bias": (est.mean(0) - truth).tolist(),
            "bias_se": bias_se.tolist()}  # fmt: skip
    return out


def truth_of(tw: np.ndarray, groups: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Delta on all paths; s.e. from `groups` disjoint path groups (paired, CRN kept)."""
    g = tw.shape[-1] // groups
    d = np.array([cs.deltas(tw[..., i * g : (i + 1) * g]) for i in range(groups)])
    return cs.deltas(tw), d.std(0, ddof=1) / np.sqrt(groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = {"hist": 200, "boot_hist": 12, "truth": 100_000, "half": 250, "b": 100, "m": 100,
                "repeat": 20, "workers": 12}  # fmt: skip
    for name, default in defaults.items():
        ap.add_argument(f"--{name}", type=int, default=default)
    ap.add_argument("--out", type=Path, default=cs.OUT)
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    git_hash = cs._git("rev-parse", "HEAD") + ("-dirty" if cs._git("status", "--porcelain") else "")
    chunks = TREE[0].spawn(a.workers * 4)
    sizes = np.full(len(chunks), a.truth // len(chunks))
    sizes[: a.truth % len(chunks)] += 1
    jobs: list[tuple[str, tuple[Any, ...]]] = [  # longest first, for load balance
        ("boot", (r, hi, a.b, a.m, a.repeat)) for hi in (2, 1, 0) for r in range(a.boot_hist)
    ]
    jobs += [("truth", (c, int(n), h)) for h in HS[:2] for c, n in zip(chunks, sizes, strict=True)]
    jobs += [("point", (r, a.half)) for r in range(a.hist)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(dispatch, jobs))
    boots = res[: 3 * a.boot_hist]
    tws = res[3 * a.boot_hist : 3 * a.boot_hist + 2 * len(chunks)]
    points = res[3 * a.boot_hist + 2 * len(chunks) :]
    cov = yaml.safe_load((cs.OUT / "coverage.yaml").read_text("utf-8"))
    truths = {h: truth_of(np.concatenate(tws[i * len(chunks) : (i + 1) * len(chunks)], axis=-1))
              for i, h in enumerate(HS[:2])}  # fmt: skip
    truths[120] = (np.array(cov["truth_delta"]), np.array(cov["truth_se"]))
    with (a.out / "horizon_histories.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in points + boots)
    by_h = {h: summarize(points, boots, h, *truths[h]) for h in HS}
    summary = {"provenance": {"git_hash": git_hash},
               "args": {k: str(v) for k, v in vars(a).items()}, "by_h": by_h}  # fmt: skip
    text = yaml.safe_dump(summary, sort_keys=False)
    (a.out / "horizon.yaml").write_text(text, "utf-8", newline="\n")
    if not a.no_log:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            for h, x in by_h.items():
                value = (
                    ";".join(f"{v:.3g}" for v in x["ratio"])
                    + "|"
                    + ";".join(f"{v:.3g}" for v in x["bias_over_s"])
                )
                scen, metric = f"diagnosis-D4-H{h}", "s_star_over_s|bias_over_s"
                csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, git_hash, "", "synthetic",
                    "6", "", "validation", "synthetic", "World()", "P2-P0", scen, metric, value,
                    "1", "coverage_diagnosis.md §7"])  # fmt: skip
    print(yaml.safe_dump(by_h, sort_keys=False))


if __name__ == "__main__":
    main()
