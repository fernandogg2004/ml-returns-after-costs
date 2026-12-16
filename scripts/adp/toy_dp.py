"""V6 (docs/math/adp.md §7): P2, P3 and P5 rules against an exactly solved toy problem.

Toy: two assets with independent two-point returns (A +25% / -10%, B +12% / -6%, probability
1/2), 4 periods, CRRA gamma = 5 on final wealth, EUR 1 per order (a trade = 2 orders), no spread,
tax or contributions. Actions: no trade, or trade to a weight of A on the grid 0, 0.1, ..., 1.
The exact value is found by full enumeration of the decision tree (48^4 = 5.3 million leaves).
Rules, restricted to the same actions, with w* the mean-variance target rounded to the grid:
  P2  never trades;  P3(delta)  trades to w* if |w - w*| > delta
  P5  trades to w* iff W h (phi(w*) - phi(w)) > cost, h = periods left, phi = mean-variance utility
This tests the idea of the P5 score in a solvable world, not the production code.
Required: no rule beats the exact value. Reported: CE shortfall in bp of the exact CE, and the
exact first-period no-trade interval by wealth. Output: experiments/adp/toy_dp.yaml

Run:  python scripts/adp/toy_dp.py
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import yaml

OUT, SNAP = Path("experiments/adp"), Path("config/data_snapshot.yaml")
GAMMA, FEE, H = 5.0, 1.0, 4
RA, RB = (0.25, -0.10), (0.12, -0.06)
GRID = np.linspace(0, 1, 11)
OUTCOMES = [(1 + a, 1 + b) for a, b in product(RA, RB)]  # equal probabilities 1/4
WEALTH, STARTS = (50.0, 200.0, 1000.0, 10_000.0), np.round(np.linspace(0, 1, 21), 2)
Arr = np.ndarray
Rule = Callable[[int, Arr, Arr], Arr]  # (period, A, B) -> bool: trade to w*

MU = np.array([np.mean(RA), np.mean(RB)])
VAR = np.array([np.var(RA), np.var(RB)])


def phi(w: Arr | float) -> Arr:
    return np.asarray(w * MU[0] + (1 - w) * MU[1]
                      - GAMMA / 2 * (w**2 * VAR[0] + (1 - w) ** 2 * VAR[1]))  # fmt: skip


W_STAR = float(GRID[int(np.argmax(phi(GRID)))])


def to_weight(a: Arr, b: Arr, x: float) -> tuple[Arr, Arr]:
    net = np.maximum(a + b - 2 * FEE, 1e-9)
    return x * net, (1 - x) * net


def step(k: int, a: Arr, b: Arr, value: Callable[[int, Arr, Arr], Arr]) -> Arr:
    """E value(k + 1, next state)."""
    return np.mean([value(k + 1, a * ra, b * rb) for ra, rb in OUTCOMES], axis=0)


def exact(k: int, a: Arr, b: Arr) -> Arr:
    if k == H:
        return np.asarray((a + b) ** (1 - GAMMA) / (1 - GAMMA))
    best = step(k, a, b, exact)
    for x in GRID:
        best = np.maximum(best, step(k, *to_weight(a, b, float(x)), exact))
    return best


def follow(rule: Rule) -> Callable[[int, Arr, Arr], Arr]:
    def value(k: int, a: Arr, b: Arr) -> Arr:
        if k == H:
            return np.asarray((a + b) ** (1 - GAMMA) / (1 - GAMMA))
        ta, tb = to_weight(a, b, W_STAR)
        go = rule(k, a, b)
        return step(k, np.where(go, ta, a), np.where(go, tb, b), value)

    return value


def p3(delta: float) -> Rule:
    return lambda k, a, b: np.abs(a / (a + b) - W_STAR) > delta


def p5(k: int, a: Arr, b: Arr) -> Arr:
    w = a + b
    return np.asarray(w * (H - k) * (phi(W_STAR) - phi(a / w)) > 2 * FEE)


RULES: dict[str, Rule] = {
    "P2": lambda k, a, b: np.zeros(a.shape, dtype=bool),
    "P3(0.05)": p3(0.05), "P3(0.10)": p3(0.10), "P3(0.25)": p3(0.25), "P5": p5,
}  # fmt: skip


def ce(u: Arr) -> Arr:
    return np.asarray(((1 - GAMMA) * u) ** (1 / (1 - GAMMA)))


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def main() -> None:
    dirty = [x for x in git("status", "--porcelain").splitlines() if "experiments/" not in x]
    table, ok = {}, True
    # every (wealth, starting weight) pair goes through one enumeration of the tree
    a0 = np.outer(WEALTH, STARTS).ravel()
    b0 = np.outer(WEALTH, 1 - STARTS).ravel()
    none_all = step(0, a0, b0, exact)
    trade_all = np.max([step(0, *to_weight(a0, b0, float(x)), exact) for x in GRID], axis=0)
    shape = (len(WEALTH), len(STARTS))
    for w0, none, trade in zip(WEALTH, none_all.reshape(shape), trade_all.reshape(shape),
                               strict=True):  # fmt: skip
        a, b = STARTS * w0, (1 - STARTS) * w0
        best = ce(np.maximum(none, trade))
        hold = STARTS[none >= trade]
        row: dict[str, object] = {"no_trade_starts": hold.tolist()}
        for name, rule in RULES.items():
            short = 1e4 * (1 - ce(follow(rule)(0, a, b)) / best)
            ok &= bool((short >= -1e-6).all())
            row[name] = {"mean_bp": float(short.mean()), "max_bp": float(short.max())}
        row["P5_no_trade_starts"] = STARTS[~p5(0, a, b)].tolist()
        table[f"W={w0:g}"] = row
    prov = {"git_hash": git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([uuid.uuid4().hex[:12],
            datetime.now(UTC).isoformat(timespec="seconds"), prov["git_hash"],
            prov["config_hash"], prov["data_snapshot_hash"], "A", "", "simulation",
            "toy problem, exact solution", "", "P2|P3|P5", "V6", "pass", str(ok), "",
            "adp.md §7 V6"])  # fmt: skip
    out = {"provenance": prov, "w_star": W_STAR, "v6_pass": ok, "table": table}
    text = yaml.safe_dump(out, sort_keys=False)
    (OUT / "toy_dp.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"V6 pass: {ok}; w* = {W_STAR}")
    for key, r in table.items():
        print(key, {n: (round(r[n]["mean_bp"], 1), round(r[n]["max_bp"], 1)) for n in RULES},  # type: ignore[index]
              "\n   exact no-trade", r["no_trade_starts"], "\n   P5 no-trade   ",
              r["P5_no_trade_starts"])  # fmt: skip


if __name__ == "__main__":
    main()
