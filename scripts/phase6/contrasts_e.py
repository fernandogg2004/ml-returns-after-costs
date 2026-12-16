"""6(h3): between-scenario contrasts on common paths (secondary_runs.md §4 VOI, §5 Kelly).

  VOI       Delta^ML_j = CE(P_j; R0) - CE(P_j; voi)    (M5 minus M0 forecasts), j = P1-P3
  kelly-R0  CE(P_j; kelly) - CE(P_j; R0)              (w*_{gamma=1} minus w*_{gamma=5} targets)
Both scenarios share the root seed, budget and horizon, so job k of one ran on the same month
paths as job k of the other (Lemma 3): each replicate difference is a CRN difference.
  --block K --root DIR   smoke: job folders DIR/<scenario>, never logged
  --block E              the logged contrasts from data/interim/phase6/secondary/<scenario>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from confirmatory_e import C0S, POLICIES, assemble
from coverage_study import _git
from secondary_e import CONFIG, OUT, dirty

from project.evaluation.bands import pointwise_crit
from project.evaluation.utility import ce_diff_standard_error, certainty_equivalent

GAMMA = 5.0
CONTRASTS = {"VOI": ("R0", "voi"), "kelly-R0": ("kelly", "R0")}  # name: (first, second)
ACTIVE = ["P1", "P2", "P3"]


def contrast(wa: list[np.ndarray], wb: list[np.ndarray]) -> dict[str, Any]:
    """Per active policy: CE(first) - CE(second) on the grid, nominal pointwise 95% band, and
    the paired MC s.e. on the point-estimate paths (same paths in both scenarios)."""
    if len(wa) != len(wb) or any(x.shape != y.shape for x, y in zip(wa, wb, strict=True)):
        raise ValueError("the two scenarios must have the same jobs and paths")
    out: dict[str, Any] = {}
    for pol in ACTIVE:
        p = POLICIES.index(pol)
        d = np.array([[certainty_equivalent(x[p, c], GAMMA) - certainty_equivalent(y[p, c], GAMMA)
                       for c in range(len(C0S))] for x, y in zip(wa, wb, strict=True)])  # fmt: skip
        est, reps = d[0], d[1:]
        se, crit = reps.std(axis=0, ddof=1), pointwise_crit(est, reps, 0.05)
        out[pol] = {"delta": est.tolist(), "sigma": se.tolist(),
                    "lower": (est - crit * se).tolist(), "upper": (est + crit * se).tolist(),
                    "mc_se": [ce_diff_standard_error(wa[0][p, c], wb[0][p, c], GAMMA)
                              for c in range(len(C0S))]}  # fmt: skip
    return out


def check_pair(first: str, second: str) -> None:
    """Same seed (one config), same budget and horizon, both logged scenario runs present."""
    cfg = yaml.safe_load(CONFIG.read_text("utf-8"))["scenarios"]
    for k in ("budget", "horizon"):
        if cfg[first].get(k) != cfg[second].get(k):
            raise SystemExit(f"{first} and {second} differ in {k}: no common paths")
    for sid in (first, second):
        if not (OUT / f"{sid}.yaml").exists():
            raise SystemExit(f"scenario {sid} has no logged E output yet")


def sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["K", "E"], default="K")
    ap.add_argument("--root", type=Path, default=Path("data/interim/phase6/secondary"))
    a = ap.parse_args()
    if a.block == "E" and (dirty() or a.root != Path("data/interim/phase6/secondary")):
        raise SystemExit("E contrasts need a clean tree and the logged job folders")
    res: dict[str, Any] = {"block": a.block, "git_hash": _git("rev-parse", "HEAD"),
                           "ce_gamma": GAMMA, "c0": C0S, "contrasts": {}}  # fmt: skip
    for name, (first, second) in CONTRASTS.items():
        if a.block == "E":
            check_pair(first, second)
        wa, wb = (assemble(a.root / s, len(list((a.root / s).glob("job_*.npz"))))
                  for s in (first, second))  # fmt: skip
        res["contrasts"][name] = {"first": first, "second": second, "jobs_sha256": [wa[2], wb[2]],
                                  "by_policy": contrast(wa[0], wb[0])}  # fmt: skip
    if a.block == "E":  # rule 7: logged before anything is written out or printed
        stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh, lineterminator="\n")
            for name, c in res["contrasts"].items():
                for pol, v in c["by_policy"].items():
                    value = "|".join(
                        f(f"{x:.6g}" for x in v[k]) for k in ("delta", "lower", "upper")
                    )
                    wr.writerow([uuid.uuid4().hex[:12], stamp, res["git_hash"], sha(CONFIG),
                                 sha(Path("config/data_snapshot.yaml")), "6", name,
                                 "secondary", "E:2012-01..2023-09", "", pol, name,
                                 "Delta|lower|upper", value, str(len(CONTRASTS) * len(ACTIVE)),
                                 "secondary_runs.md §4-5; nominal pointwise 95%"])  # fmt: skip
    dest = OUT if a.block == "E" else a.root
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "contrasts.yaml").write_text(
        yaml.safe_dump(res, sort_keys=False), "utf-8", newline="\n"
    )
    print(f"contrasts written to {dest / 'contrasts.yaml'}")


if __name__ == "__main__":
    main()
