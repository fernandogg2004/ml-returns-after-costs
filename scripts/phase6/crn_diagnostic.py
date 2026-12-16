"""6(h3d): variance reduction from common random numbers (secondary_runs.md §8).

Uses only the confirmatory job files (no new simulation). For each comparison A - P and C0:
  rho = v_ind / v_CRN, with v_CRN = Var(CE_A - CE_P) on common paths and, by Proposition 4,
  v_ind = Var CE_A + Var CE_P (the variance on independent path sets of the same size).
(1) delta method on the point job (M0 paths) and on every replicate (M paths): median and IQR;
(2) empirical: the point paths split into 20 disjoint sets; ratio of sample variances, with an
    interval from resampling the sets;
(3) band width without CRN (approximation, law of total variance):
    sigma_ind / sigma = sqrt(1 + mean_b(v_ind,b - v_CRN,b) / sigma^2).
  --jobs DIR --no-log   smoke run on any job folder;  default: the logged run on E's jobs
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
from confirmatory_e import C0S, COMPARISONS, GAMMA, assemble
from coverage_study import _git

from project.evaluation.utility import (
    ce_diff_standard_error,
    ce_standard_error,
    certainty_equivalent,
)

SETS, RESAMPLES, SEED = 20, 2000, 20261129


def delta_method(wa: np.ndarray, wp: np.ndarray) -> tuple[float, float]:
    """(v_CRN, v_ind) of the CE difference on one set of paths (variances of the mean)."""
    v_crn = ce_diff_standard_error(wa, wp, GAMMA) ** 2
    return v_crn, ce_standard_error(wa, GAMMA) ** 2 + ce_standard_error(wp, GAMMA) ** 2


def empirical(wa: np.ndarray, wp: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """(Var_r CE_A,r + Var_r CE_P,r) / Var_r Delta_r over disjoint path sets r, with a 95%
    percentile interval from resampling the sets (they are i.i.d. given the history)."""
    n = len(wa) // SETS
    ca = np.array([certainty_equivalent(wa[r * n : (r + 1) * n], GAMMA) for r in range(SETS)])
    cp = np.array([certainty_equivalent(wp[r * n : (r + 1) * n], GAMMA) for r in range(SETS)])

    def ratio(i: np.ndarray) -> float:
        return float((ca[i].var(ddof=1) + cp[i].var(ddof=1)) / (ca[i] - cp[i]).var(ddof=1))

    draws = [ratio(rng.integers(0, SETS, SETS)) for _ in range(RESAMPLES)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"rho": ratio(np.arange(SETS)), "lo": float(lo), "hi": float(hi), "paths_per_set": n}


def diagnose(w: list[np.ndarray]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {}
    for name, (i, j, *_) in COMPARISONS.items():
        rows: dict[str, list[Any]] = {k: [] for k in ("rho_point", "rho_reps_q25_q50_q75",
                                                      "empirical", "band_ratio")}  # fmt: skip
        for c in range(len(C0S)):
            vc, vi = delta_method(w[0][i, c], w[0][j, c])
            reps = np.array([delta_method(x[i, c], x[j, c]) for x in w[1:]])  # (B, 2)
            d = [certainty_equivalent(x[i, c], GAMMA) - certainty_equivalent(x[j, c], GAMMA)
                 for x in w[1:]]  # fmt: skip
            sigma2 = float(np.var(d, ddof=1))
            rows["rho_point"].append(vi / vc)
            rows["rho_reps_q25_q50_q75"].append(
                np.quantile(reps[:, 1] / reps[:, 0], [0.25, 0.5, 0.75]).tolist()
            )
            rows["empirical"].append(empirical(w[0][i, c], w[0][j, c], rng))
            rows["band_ratio"].append(float(np.sqrt(1 + np.mean(reps[:, 1] - reps[:, 0]) / sigma2)))
        out[name] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, default=Path("data/interim/phase6/confirmatory"))
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/phase6/crn_diagnostic.yaml"))
    a = ap.parse_args()
    if not a.no_log and _git("status", "--porcelain"):
        raise SystemExit("the logged run needs a clean tree")
    w, _, digest = assemble(a.jobs, len(list(a.jobs.glob("job_*.npz"))))
    res = diagnose(w)
    head = _git("rev-parse", "HEAD")
    if not a.no_log:  # rule 7: logged before anything is written out or printed
        script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        snap = hashlib.sha256(Path("config/data_snapshot.yaml").read_bytes()).hexdigest()[:16]
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh, lineterminator="\n")
            for name, r in res.items():
                value = "|".join(
                    ";".join(f"{v:.4g}" for v in vals)
                    for vals in (
                        r["rho_point"],
                        [e["rho"] for e in r["empirical"]],
                        r["band_ratio"],
                    )
                )
                wr.writerow([uuid.uuid4().hex[:12], stamp, head, script, snap, "6", "",
                             "diagnostic", "E:2012-01..2023-09", "M5", name, "primary S1",
                             "rho_delta|rho_empirical|band_ratio", value, "",
                             "secondary_runs.md §8; confirmatory jobs " + digest])  # fmt: skip
    doc = {"spec": "docs/math/secondary_runs.md §8", "git_hash": head, "jobs_sha256": digest,
           "jobs": len(w), "sets": SETS, "resamples": RESAMPLES, "seed": SEED, "c0": C0S,
           "comparisons": res}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8", newline="\n")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
