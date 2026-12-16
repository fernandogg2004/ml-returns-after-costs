"""Phase 7 platform-equivalence test (docs/math/live_record.md §5, batch l5).

Decides origin 2026-08 from the 2026-11-19 snapshot with the live code (no settled month: the
preview buys at end-of-August prices) and compares it with
  (a) the holdout run's committed forecasts and targets for that origin (Windows, h4h), and
  (b) a reference decision written by --write on the machine that ran every earlier phase.
Acceptance: forecasts, w* and Sigma within 1e-8; P0-P3 intended units and cash within 1e-8.
P4 (MIQP with a time limit) is compared and reported, but only its solver gap binds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_live as L
from confirmatory_e import frozen

from project.live import vintage as V

ORIGIN, TOL = pd.Period("2026-08", "M"), 1e-8
REF = Path("experiments/live/equivalence_2026-08.json")
HOLD = Path("experiments/phase6/holdout")


def decision(snapshot: Path) -> dict[str, Any]:
    e = {"origin": str(ORIGIN)} | L.signals(V.load(snapshot), ORIGIN)
    e |= L.preview([e], [], frozen())
    return e


def gap(a: Any, b: Any) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def against_holdout(e: dict[str, Any]) -> dict[str, float]:
    inds = e["industries"]
    fc = pd.read_parquet(HOLD / "forecasts_h.parquet")
    fc = fc[fc["month"].astype(str) == str(ORIGIN)].set_index("industry").loc[inds]
    t = pd.read_parquet(HOLD / "targets_h.parquet")
    t = t[(t["origin"] == str(ORIGIN)) & (t["model"] == "M5")]
    out = {m: gap(e["mu"][m], fc[m]) for m in ("M0_zero", "M3_ridge", "M5_lgbm")}
    for g in ("2", "5", "10"):
        w = t[t["gamma"] == float(g)].set_index("industry").loc[inds, "w"]
        out[f"w_star_{g}"] = gap(e["w_star"][g], w)
    return out


def against_reference(e: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
    out = {"sigma": gap(e["sigma"], ref["sigma"])}
    out |= {f"mu_{m}": gap(e["mu"][m], ref["mu"][m]) for m in e["mu"]}
    out |= {f"w_star_{g}": gap(e["w_star"][g], ref["w_star"][g]) for g in e["w_star"]}
    for k, v in e["intended"].items():
        r = ref["intended"][k]
        assets = sorted(set(v["units"]) | set(r["units"]))
        units = gap(
            [v["units"].get(a, 0.0) for a in assets], [r["units"].get(a, 0.0) for a in assets]
        )
        out[k] = max(units, abs(v["cash"] - r["cash"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=Path("data/raw"))
    ap.add_argument("--write", action="store_true", help="write the reference decision")
    a = ap.parse_args()
    e = decision(a.snapshot)
    hold = against_holdout(e)
    print("vs holdout run:", {k: f"{v:.2e}" for k, v in hold.items()})
    if a.write:
        REF.parent.mkdir(parents=True, exist_ok=True)
        REF.write_text(json.dumps(e, sort_keys=True), "utf-8")
        print(f"reference written: {REF}")
        return
    ref = against_reference(e, json.loads(REF.read_text("utf-8")))
    bad = {k: v for k, v in {**hold, **ref}.items() if v > TOL and not k.startswith("P4|")}
    p4 = {k: v for k, v in ref.items() if k.startswith("P4|")}
    print("vs reference: max non-P4 gap", f"{max(v for k, v in ref.items() if k not in p4):.2e}",
          "| P4 max gap", f"{max(p4.values()):.2e}")  # fmt: skip
    if bad:
        raise SystemExit(f"equivalence FAILED (tolerance {TOL}): {bad}")
    print("equivalence passed")


if __name__ == "__main__":
    main()
