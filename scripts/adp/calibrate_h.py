"""P5's horizon h on K (docs/math/adp.md §5.5).

h in {0, 1, 3, 6, 12, 24} on the 500 common paths of the Phase 6 calibration (same seed child), at
C0 = 1,000 with the primary costs; h = 0 is P2 and must reproduce the stored Phase 6 P2 wealth.
  selected   the §6.1 rule of evaluation.md: argmax CE, then the smallest h in its tie set
  run_h      the h evaluated on E: the selected one, or the best h >= 1 (argmax) if h = 0 wins
  fresh      CE of run_h and P2 on 500 new paths (removes the simulation part of selection bias)
Order: wealth -> log rows -> experiments/adp/calibration.yaml and the freeze file -> print.

Run:  python scripts/adp/calibrate_h.py [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "phase6"))
from calibration_k import C0, GAMMA, ROOT, H, k_block, primary_costs  # type: ignore[import-not-found]  # fmt: skip

from project.evaluation.bundles import path_from_indices
from project.evaluation.calibration import select
from project.evaluation.harness import Setting, index_paths, make_policy
from project.evaluation.load import load_store, ter_map
from project.evaluation.utility import (
    ce_diff_standard_error,
    ce_standard_error,
    certainty_equivalent,
)
from project.policies.adp import P5
from project.simulator.run import run_path
from project.simulator.tax import load_scale

HS, M, FRESH_SEED = (0, 1, 3, 6, 12, 24), 500, 20261217
OUT, FREEZE = Path("experiments/adp"), Path("config/experiments/adp_selected.yaml")
SNAP = Path("config/data_snapshot.yaml")
_S: list[Any] = []


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def _init(b: list[float]) -> None:
    store = load_store("K")
    _S[:] = [store, ter_map(store.industries), load_scale(), b]


def job(spec: tuple[list[int], tuple[int, ...]]) -> list[tuple[float, int, int]]:
    """(wealth, months with a band trade, violation) for each h on one path."""
    idx, hs = spec
    store, ter, scale, b = _S
    path, sig, mu = path_from_indices(store, np.array(idx), ter, "M5", GAMMA, 2)
    out = []
    for h in hs:
        st = Setting(gamma=GAMMA, horizon=H, costs=primary_costs(), params={"P5": {"h": h, "b": b}})
        pol = make_policy("P5", sig, mu, C0, st, scale)
        assert isinstance(pol, P5)
        res = run_path(path, pol, C0, st.a, st.costs, scale)
        out.append((res.wealth_after_tax, sum(d > 0 for d in pol.chosen), int(res.violation)))
    return out


def stats(w: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    return {"ce": certainty_equivalent(w, GAMMA), "se": ce_standard_error(w, GAMMA),
            "minus_p2": certainty_equivalent(w, GAMMA) - certainty_equivalent(ref, GAMMA),
            "minus_p2_se": ce_diff_standard_error(w, ref, GAMMA)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if [x for x in git("status", "--porcelain").splitlines() if "experiments/" not in x]:
        raise SystemExit("the logged calibration needs a clean tree (besides experiments/)")
    design = yaml.safe_load((OUT / "design_numbers.yaml").read_text("utf-8"))
    b = [float(x) for x in design["b"][: max(HS)]]
    store = load_store("K")
    block, t = float(k_block(store)["mean_block"]), len(store.months)
    common = index_paths(np.random.default_rng(np.random.SeedSequence(ROOT).spawn(2)[0]), t, block,
                         M, H, False).tolist()  # fmt: skip
    fresh = index_paths(np.random.default_rng(FRESH_SEED), t, block, M, H, False).tolist()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(b,)) as ex:
        r = np.array(list(ex.map(job, [(i, HS) for i in common], chunksize=5)))  # path, h, field
        w = r[:, :, 0].T
        old = [
            json.loads(x)
            for x in Path("experiments/phase6/calibration_jobs.jsonl").read_text().splitlines()
        ]
        p2 = [x["w"] for x in sorted((x for x in old if x["name"] == "P2"), key=lambda x: x["j"])]
        if not np.array_equal(w[0], np.array(p2)):
            raise SystemExit("h = 0 does not reproduce the stored P2 wealth: paths differ")
        sel = select(w, GAMMA, HS, less_trading=float)
        chosen = HS[sel.chosen]
        best_pos = HS[1 + int(np.argmax(sel.ce[1:]))]
        run_h = chosen if chosen > 0 else best_pos
        f = np.array(list(ex.map(job, [(i, (0, run_h)) for i in fresh], chunksize=5)))
    table = {h: stats(w[i], w[0]) | {"band_months_mean": float(r[:, i, 1].mean()),
                                     "violations": int(r[:, i, 2].sum())}
             for i, h in enumerate(HS)}  # fmt: skip
    prov = {"git_hash": git("rev-parse", "HEAD"),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        for h, s in table.items():
            csv.writer(fh).writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"],
                prov["config_hash"], prov["data_snapshot_hash"], "A", "", "calibration",
                "K:2000-02..2011-12", "M5", f"P5(h={h})", "calibration-K C0=1000",
                "CE|se|minus_P2|paired_se", f"{s['ce']:.6g}|{s['se']:.4g}|{s['minus_p2']:.4g}|"
                f"{s['minus_p2_se']:.4g}", len(HS), "adp.md §5.5"])  # fmt: skip
    out = {"provenance": prov, "c0": C0, "paths": M, "mean_block": block, "table": table,
           "ties": [HS[i] for i in sel.ties], "argmax": HS[sel.best], "selected_h": chosen,
           "run_h": run_h, "fresh": {"seed": FRESH_SEED, "P2": stats(f[:, 0, 0], f[:, 0, 0]),
                                     f"P5(h={run_h})": stats(f[:, 1, 0], f[:, 0, 0])}}  # fmt: skip
    text = yaml.safe_dump(out, sort_keys=False)
    (OUT / "calibration.yaml").write_text(text, encoding="utf-8", newline="\n")
    frz = {"source": "scripts/adp/calibrate_h.py, " + prov["git_hash"], "kappa": 1.0,
           "selected_h": chosen, "run_h": run_h, "b": b, "growth": 0.005}  # fmt: skip
    FREEZE.write_text(yaml.safe_dump(frz, sort_keys=False), encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
