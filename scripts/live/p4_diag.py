"""Diagnose P4's platform mismatch (live_record.md §5): solver audit for the 12 P4 accounts.

Uses the committed reference decision for origin 2026-08 (experiments/live/equivalence_2026-08.json,
so no refit is needed) and solves each P4 account's first-month MIQP twice in a row. Prints and
writes, per account and repeat: SCIP status, objective of the returned point, dual bound, relative
gap, seconds, whether P2's fallback was used, and the post-trade weights.
Questions it answers: does the time limit bind? Are two solves on the same machine identical?
Are different solutions equally good (objectives within the gap)?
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

from project.evaluation.bundles import MARKET
from project.evaluation.harness import costs_for, make_policy
from project.evaluation.load import ter_map
from project.live import record as R
from project.policies.rules import Signals
from project.simulator.market import build_path
from project.simulator.run import run_path
from project.simulator.tax import load_scale


def solve_all(e: dict[str, Any], sel: dict[str, Any]) -> list[dict[str, Any]]:
    inds = e["industries"]
    m = pd.Period(e["origin"], "M") + 1
    path = build_path(R.placeholder(m, [*inds, MARKET]), [m], ter_map(inds), start=m)
    scale, out = load_scale(), []
    for a in (x for x in L.ACCOUNTS if x.policy == "P4"):
        st = L.setting(sel, a.gamma)
        sig = Signals(inds, np.array([e["w_star"][f"{a.gamma:g}"]]), np.array([e["sigma"]]))
        for rep in (1, 2):
            pol = make_policy("P4", sig, np.array([e["mu"]["M5_lgbm"]]), a.c0, st, scale)
            run_path(path, pol, a.c0, st.a, costs_for("P4", st), scale)
            s = pol.solves[0]  # type: ignore[attr-defined]
            gap = abs(s.bound - s.objective) / max(abs(s.objective), 1e-12) if s.found else None
            out.append({"account": a.key, "repeat": rep, "status": s.status, "found": s.found,
                        "objective": s.objective, "bound": s.bound, "rel_gap": gap,
                        "seconds": s.seconds, "fallback": bool(pol.fallbacks),  # type: ignore[attr-defined]
                        "weights": {i: float(w) for i, w in zip(inds, s.weights, strict=True)
                                    if w > 1e-6}})  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    e = json.loads(Path("experiments/live/equivalence_2026-08.json").read_text("utf-8"))
    rows = solve_all(e, frozen())
    a.out.write_text(json.dumps(rows, indent=1), "utf-8")
    for r in rows:
        print(f"{r['account']:>13} rep{r['repeat']} {r['status']:>10} obj {r['objective']:.8f} "
              f"gap {r['rel_gap']} {r['seconds']:.1f}s fallback={r['fallback']} "
              f"top {sorted(r['weights'].items(), key=lambda x: -x[1])[:3]}")  # fmt: skip


if __name__ == "__main__":
    main()
