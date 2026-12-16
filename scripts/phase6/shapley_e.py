"""6(h4f): Shapley decomposition of the CE gaps over {fee, spread, tax} (diagnostics.md §5.2).

v(S) = CE^a - CE^b with the frictions in S on and the rest off (fee 0, spread S0, tax off).
The 8 subsets are 8 secondary scenarios run by secondary_e.py on the shared root seed and
budget, so every replicate's v(S) are CRN differences on the same paths (secondary_runs.md
Lemma 3). This script only reads their job files: point phi_i, the frictionless gap v(empty),
the efficiency check of Proposition 4, and nominal pointwise 95% percentile-t bands from the
replicate phi*b. Comparisons: P3 - P1 (the H5 gap), P2 - P0 and P3 - P0.
  --root DIR  where the scenario job folders are (default: the logged runs); a non-default
              root is a smoke run, never logged
"""

from __future__ import annotations

import argparse
import csv
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from confirmatory_e import C0S, COMPARISONS, assemble, frozen
from coverage_study import _git
from realized_e import _plain, _sha
from secondary_e import CONFIG, scenario, summarize

from project.evaluation.bands import pointwise_crit
from project.evaluation.decomposition import shapley

PLAYERS = ("fee", "spread", "tax")
ON = {"R0": PLAYERS, "f0": ("spread", "tax"), "s0": ("fee", "tax"), "taxoff": ("fee", "spread"),
      "fs0": ("tax",), "ft0": ("spread",), "st0": ("fee",), "off0": ()}  # fmt: skip
ROOT, OUT = Path("data/interim/phase6/secondary"), Path("experiments/phase6/shapley")
RUN_OUTPUTS = (":(exclude)experiments/log.csv", ":(exclude)" + OUT.as_posix())


def gaps(ce: np.ndarray, reps: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(point, replicates) of CE^a - CE^b per comparison; ce (policy, C0), reps (B, policy, C0)."""
    return {n: (ce[i] - ce[j], reps[:, i] - reps[:, j]) for n, (i, j, *_) in COMPARISONS.items()}


def decompose(v: dict[frozenset[str], tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """phi_i, v(empty) and their bands for one comparison; v maps each subset to (point, reps)."""
    pt = shapley({s: x[0] for s, x in v.items()}, PLAYERS)
    rep = shapley({s: x[1] for s, x in v.items()}, PLAYERS)
    pt["none"], rep["none"] = v[frozenset()][0], v[frozenset()][1]
    resid = v[frozenset(PLAYERS)][0] - pt["none"] - sum(pt[i] for i in PLAYERS)
    if np.max(np.abs(resid)) > 1e-8 * max(1.0, np.max(np.abs(v[frozenset(PLAYERS)][0]))):
        raise AssertionError("Proposition 4 (efficiency) fails")
    out: dict[str, Any] = {"total": v[frozenset(PLAYERS)][0].tolist(), "efficiency_resid":
                           float(np.max(np.abs(resid)))}  # fmt: skip
    for k in ("none", *PLAYERS):
        se, crit = rep[k].std(axis=0, ddof=1), pointwise_crit(pt[k], rep[k], 0.05)
        out[k] = {
            "est": pt[k].tolist(),
            "sigma": se.tolist(),
            "lower": (pt[k] - crit * se).tolist(),
            "upper": (pt[k] + crit * se).tolist(),
        }
    return out


def load(root: Path, cfg: dict[str, Any], sel: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """CE point grid and replicate grids per scenario, from its committed job files."""
    budgets = {sid: scenario(cfg, sid, sel)[2] for sid in ON}
    if len({tuple(sorted(b.items())) for b in budgets.values()}) != 1:
        raise SystemExit("the 8 Shapley scenarios must share one budget (common paths)")
    out = {}
    for sid in ON:
        st, gamma, bud = scenario(cfg, sid, sel)
        n = int(bud["b"]) + 1 if root == ROOT else len(list((root / sid).glob("job_*.npz")))
        w, _, digest = assemble(root / sid, n)  # smoke roots hold a smaller budget
        s = summarize(w, st, gamma, sup_t=False)
        out[sid] = {"ce": np.array(s["ce"]), "reps": s["ce_reps"], "jobs_sha256": digest}
    return out


def log_rows(res: dict[str, Any], prov: dict[str, Any]) -> None:
    """Rule 7: 3 secondary rows (one per comparison) before anything is written or printed."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for name, d in res.items():
            value = "|".join(f(f"{x:.6g}" for x in d[k]["est"]) for k in ("none", *PLAYERS))
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                         prov["data_snapshot_hash"], "6", "h4", "secondary", "E:2012-01..2023-09",
                         "M5", name, "shapley", "v0|phi_fee|phi_spread|phi_tax", value, "",
                         "diagnostics.md §5.2; nominal pointwise 95%; grid C0 "
                         + f(f"{c:g}" for c in C0S)])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    smoke = a.root != ROOT
    changed = _git("status", "--porcelain", "--", ".", *RUN_OUTPUTS)
    if not smoke and changed:
        raise SystemExit("a logged run needs a clean tree")
    sel, cfg = frozen(), yaml.safe_load(CONFIG.read_text("utf-8"))
    data = load(a.root, cfg, sel)
    g = {sid: gaps(x["ce"], x["reps"]) for sid, x in data.items()}
    res = {n: decompose({frozenset(ON[sid]): g[sid][n] for sid in ON}) for n in COMPARISONS}
    prov: dict[str, Any] = {"git_hash": _git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
            "config_hash": _sha(CONFIG), "script_sha256": _sha(Path(__file__)),
            "data_snapshot_hash": _sha(Path("config/data_snapshot.yaml")),
            "jobs_sha256": {sid: x["jobs_sha256"] for sid, x in data.items()}}  # fmt: skip
    if not smoke:
        log_rows(res, prov)
    dest = Path("data/interim/phase6/smoke_shapley") if smoke else OUT
    dest.mkdir(parents=True, exist_ok=True)
    doc = {"spec": "docs/math/diagnostics.md §5.2", "provenance": prov, "c0": C0S,
           "players_on": {sid: list(v) for sid, v in ON.items()}, "comparisons": res}  # fmt: skip
    (dest / "shapley.yaml").write_text(yaml.safe_dump(_plain(doc), sort_keys=False), "utf-8",
                                       newline="\n")  # fmt: skip
    print(f"Shapley: {len(res)} comparisons written to {dest}")


if __name__ == "__main__":
    main()
