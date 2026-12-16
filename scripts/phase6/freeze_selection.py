"""6(g3): freeze the calibration choices (docs/math/evaluation.md §6.1, "Freeze").

Reads the committed calibration outputs, re-applies the §6.1 selection rule to the per-path
wealth in calibration_jobs.jsonl (an independent check of calibration.yaml), and writes
config/experiments/phase6_selected.yaml: delta-hat, the P4 configuration, the K block length,
the seed and the git hash of the calibration run, plus a hash of the job file it came from.
Nothing here runs a policy or reads E. Refuses to overwrite an existing freeze file.
Run:  python scripts/phase6/freeze_selection.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from calibration_k import DELTAS, GAMMA, P4_GRID, P4_LIMIT, ROOT

from project.evaluation.calibration import p3_key, p4_key, select

CAL = Path("experiments/phase6")
FREEZE = Path("config/experiments/phase6_selected.yaml")


def reselect(rows: list[dict[str, Any]], name: str, configs: list[Any], key: Any) -> Any:
    """wealth[config, path] for `name` from the job rows -> the §6.1 choice."""
    by = {(r["c"], r["j"]): r["w"] for r in rows if r["name"] == name}
    m = 1 + max(j for _, j in by)
    w = np.array([[by[c, j] for j in range(m)] for c in range(len(configs))])
    return configs[select(w, GAMMA, configs, key).chosen]


def freeze() -> dict[str, Any]:
    jobs = (CAL / "calibration_jobs.jsonl").read_bytes()
    rows = [json.loads(x) for x in jobs.decode().splitlines()]
    cal = yaml.safe_load((CAL / "calibration.yaml").read_text("utf-8"))
    p3 = reselect(rows, "P3", [{"delta": d} for d in DELTAS], p3_key)
    p4 = reselect(rows, "P4", P4_GRID, p4_key)
    if p3 != cal["P3"]["chosen"] or p4 != cal["P4"]["chosen"]:
        raise RuntimeError(f"calibration.yaml disagrees with the job file: {p3}, {p4}")
    if "-dirty" in cal["provenance"]["git_hash"]:
        raise RuntimeError("the calibration run was not from a clean tree")
    return {
        "spec": "docs/math/evaluation.md §6.1; applies to every Layer-C run, incl. D-009 H=24",
        "P3": {"delta": float(p3["delta"])},
        "P4": {**p4, "time_limit": P4_LIMIT},
        "k_block_length": float(cal["block"]["mean_block"]),
        "seed": ROOT,
        "calibration": {
            "git_hash": cal["provenance"]["git_hash"],
            "config_hash": cal["provenance"]["config_hash"],
            "data_snapshot_hash": cal["provenance"]["data_snapshot_hash"],
            "jobs_sha256": hashlib.sha256(jobs).hexdigest()[:16],
            "c0": float(cal["c0"]),
            "costs": cal["costs"],
            "paths": {"P3": int(cal["P3"]["paths"]), "P4": int(cal["P4"]["paths"])},
        },
    }


def main() -> None:
    if FREEZE.exists():
        raise SystemExit(f"{FREEZE} exists: the freeze is write-once (record a deviation instead)")
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(freeze(), sort_keys=False, allow_unicode=True)
    FREEZE.write_text(text, "utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
