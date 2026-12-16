"""P4 computational budget gate (policies.md §8, §8a): time the MIQP at full size.

Synthetic instances (the solve cost depends on problem size and structure, not on the data):
N = 49 assets, monthly covariance with eigenvalues in [1e-3, 2e-2], forecasts N(0, 0.003),
wealth W in {1,000, 10,000} EUR, held assets in {10, 49}, lots per held asset in {1, 12, 60, 120}
(monthly plans add one lot per asset per month; 120 = a full 10-year path), merged into at most
L_max = 4 FIFO buckets as P4 sees them (approximation A-1, D-008), 2 instances each, time limit
20 s, gap 1e-4. Run 1 (commit 4004550, exact lots, 60 s) failed the gate: see
experiments/phase5/benchmark_p4_run1.log.
Projection (policies.md §8a): evaluation B*M*H*3 = 20*20*120*3 = 144,000 solves plus calibration
12*20*120 = 28,800, on 12 cores; if the projected wall time exceeds 72 h, B and M are halved.
Not an evaluation (no data, no OOS number), so nothing is added to experiments/log.csv.

Run:  python scripts/phase5/benchmark_p4.py
"""

from __future__ import annotations

import hashlib
import itertools
import platform
import subprocess
from pathlib import Path

import numpy as np
import yaml

from project.policies.miqp import P4Inputs, P4Params, solve_p4
from project.policies.p4 import bucket_lots
from project.simulator.engine import Costs
from project.simulator.tax import load_scale

OUT = Path("experiments/phase5/benchmark_p4.yaml")
N, REPS, L_MAX, CORES, LIMIT_H = 49, 2, 4, 12, 72.0
SOLVES = 20 * 20 * 120 * 3 + 12 * 20 * 120  # evaluation + calibration (§8a)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def instance(rng: np.random.Generator, wealth: float, held: int, lots: int) -> P4Inputs:
    u, _ = np.linalg.qr(rng.normal(size=(N, N)))
    sigma = (u * np.geomspace(1e-3, 2e-2, N)) @ u.T
    prices = rng.uniform(5, 50, N)
    idx = rng.choice(N, held, replace=False)
    per_asset = 0.9 * wealth / held
    lot_list: list[list[tuple[float, float]]] = [[] for _ in range(N)]
    for i in idx:
        cost = prices[i] * rng.uniform(0.7, 1.3, lots)  # unit costs around the current price
        units = per_asset / lots / cost
        lot_list[i] = bucket_lots(list(zip(units.tolist(), cost.tolist(), strict=True)), L_MAX)
    return P4Inputs(
        mu=rng.normal(0, 0.003, N), sigma=sigma, gamma=5.0, prices=prices, lots=lot_list,
        cash=0.1 * wealth - 100.0 if wealth > 1000 else 0.0, a=100.0,
        recent_buy=rng.random(N) < 0.3, recent_loss_sale=np.zeros(N, bool),
        ytd_result=0.0, carryforward=0.0, scale=load_scale(), costs=Costs(1.0, 0.0, 0.001),
    )  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(20261120)
    rows = []
    for wealth, held, lots in itertools.product((1_000.0, 10_000.0), (10, 49), (1, 12, 60, 120)):
        for _ in range(REPS):
            sol = solve_p4(instance(rng, wealth, held, lots), P4Params(time_limit=20.0))
            gap = abs(sol.bound - sol.objective) / max(abs(sol.bound), 1e-12) if sol.found else None
            rows.append({"wealth": wealth, "held": held, "lots": lots, "seconds": sol.seconds,
                         "status": sol.status, "found": sol.found, "rel_gap": gap})  # fmt: skip
            print(rows[-1], flush=True)
    secs = np.array([r["seconds"] for r in rows])
    wall_h = float(np.median(secs)) * SOLVES / CORES / 3600
    summary = {
        "provenance": {
            "git_hash": _git("rev-parse", "HEAD")
            + ("-dirty" if _git("status", "--porcelain") else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "machine": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "median_seconds": float(np.median(secs)),
        "max_seconds": float(secs.max()),
        "no_solution": int(sum(not r["found"] for r in rows)),
        "projected_wall_hours_12_cores": wall_h,
        "budget_rule": "B=M=20" if wall_h <= LIMIT_H else "halve to B=M=10 (wall time > 72 h)",
        "rows": rows,
    }
    OUT.write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8", newline="\n")
    print({k: v for k, v in summary.items() if k != "rows"})


if __name__ == "__main__":
    main()
