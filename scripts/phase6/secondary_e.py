"""6(h3): secondary runs on E, one scenario at a time (docs/math/secondary_runs.md §1-§3).

Each scenario of config/experiments/phase6_secondary.yaml changes one thing from the primary
configuration; P0-P3 run on common paths with the shared root seed (Lemma 3), and the seed
layout, job files and resumption are those of confirmatory_e.py (imported, not edited).
  --scenario ID --block K   smoke run (structure only), never logged, outputs under --out
  --scenario ID --block E   the logged run: clean tree, committed config and freeze file
Bands: pointwise 95% percentile-t, nominal (§1); h24 adds sup-t at the confirmatory levels (§3).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from confirmatory_e import C0S, COMPARISONS, POLICIES, assemble, frozen, run_jobs, seed_jobs
from coverage_study import _git

from project.evaluation.bands import pointwise_crit, sup_t_band
from project.evaluation.harness import RunState, Setting
from project.evaluation.load import load_store, scenario_costs, ter_map
from project.evaluation.utility import ce_diff_standard_error, certainty_equivalent
from project.simulator.tax import load_scale

CONFIG, OUT = Path("config/experiments/phase6_secondary.yaml"), Path("experiments/phase6/secondary")
FRICTIONS = Path("config/frictions.yaml")
RUN_OUTPUTS = (":(exclude)experiments/log.csv", ":(exclude)experiments/phase6/secondary")


def dirty() -> str:
    """Uncommitted changes other than this runner's own outputs (log rows, result files), so
    the scenarios can run one after another on one commit."""
    return _git("status", "--porcelain", "--", ".", *RUN_OUTPUTS)


def scenario(cfg: dict[str, Any], sid: str, sel: dict[str, Any]) -> tuple[Setting, float, dict]:
    """(Setting, CE gamma, budget) for one scenario; values that are facts come from frictions."""
    sc = cfg["scenarios"][sid]
    broker = yaml.safe_load(FRICTIONS.read_text("utf-8"))["broker"]
    costs, s_p0 = scenario_costs(sc.get("spread", "S1"), sc.get("plan_fee", "plan_fee_0"))
    if "fee" in sc:
        if sc["fee"] not in broker["fee_regular_order_robustness_grid"]["values"]:
            raise ValueError(f"fee {sc['fee']} is not on the registered robustness grid")
        costs = replace(costs, fee=float(sc["fee"]))
    day = broker["plan_execution_day_of_month"]["scenarios"][sc.get("plan_day", "day_2")]["value"]
    gamma = float(sc.get("gamma", 5.0))
    st = Setting(gamma=float(sc.get("target_gamma", gamma)), model=sc.get("model", "M5"),
                 a=float(sc.get("a", 100.0)), horizon=int(sc.get("horizon", 120)),
                 plan_dom=int(day), tax_on=bool(sc.get("tax_on", True)), costs=costs,
                 params={"P3": {"delta": sel["P3"]["delta"]}}, p0_half_spread=s_p0,
                 readings=tuple(sc.get("readings", ["a", "a", "a"])),  # type: ignore[arg-type]
                 two_month=bool(sc.get("two_month", True)))  # fmt: skip
    return st, gamma, {**cfg["budget"], **sc.get("budget", {})}


def summarize(w: list[np.ndarray], st: Setting, gamma: float, sup_t: bool) -> dict[str, Any]:
    """§1 secondary summary: CE, Delta, sigma, pointwise 95% band (and sup-t for h24)."""

    def grid(x: np.ndarray) -> np.ndarray:
        return np.array([[certainty_equivalent(x[p, c], gamma) for c in range(len(C0S))]
                         for p in range(len(POLICIES))])  # fmt: skip

    pt, reps = grid(w[0]), np.array([grid(x) for x in w[1:]])
    paid = np.array(C0S) + st.horizon * st.a
    out: dict[str, Any] = {"ce": pt.tolist(), "ce_reps": reps, "comparisons": {}}
    for name, (i, j, alpha, _, _) in COMPARISONS.items():
        est, d = pt[i] - pt[j], reps[:, i] - reps[:, j]
        se, crit = d.std(axis=0, ddof=1), pointwise_crit(est, d, 0.05)
        c = {"delta": est.tolist(), "sigma": se.tolist(), "lower": (est - crit * se).tolist(),
             "upper": (est + crit * se).tolist(), "pointwise_crit_95": crit.tolist(),
             "mc_se": [ce_diff_standard_error(w[0][i, k], w[0][j, k], gamma)
                       for k in range(len(C0S))],
             "delta_over_c0": (est / np.array(C0S)).tolist(),
             "delta_over_paid": (est / paid).tolist()}  # fmt: skip
        if sup_t:
            b = sup_t_band(est, d, alpha)
            c["sup_t"] = {"alpha": alpha, "crit": b.crit, "lower": b.lower.tolist(),
                          "upper": b.upper.tolist(), "excluded": b.excluded.tolist()}  # fmt: skip
        out["comparisons"][name] = c
    return out


def log_rows(sid: str, summ: dict[str, Any], prov: dict[str, str], n_family: int) -> None:
    """3 secondary rows and 4 reported CE rows for one scenario, before anything is printed."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    rows = [("secondary", name, "Delta|lower|upper",
             "|".join(f(f"{v:.6g}" for v in c[k]) for k in ("delta", "lower", "upper")))
            for name, c in summ["comparisons"].items()]  # fmt: skip
    rows += [("reported", p, "CE", f(f"{v:.6g}" for v in summ["ce"][i]))
             for i, p in enumerate(POLICIES)]  # fmt: skip
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for purpose, pol, metric, value in rows:
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                         prov["data_snapshot_hash"], "6", sid, purpose, "E:2012-01..2023-09",
                         prov["model"], pol, sid, metric, value, str(n_family),
                         "secondary_runs.md §1; nominal pointwise 95%; grid C0 "
                         + f(f"{c:g}" for c in C0S)])  # fmt: skip


def projected_days(cfg: dict[str, Any], tbar: float, workers: int = 12) -> dict[str, float]:
    """§2 gate (approximation): days per scenario on `workers` cores from the measured CPU s per
    (path, C0) for P0-P3 at H = 120 (profile_e.yaml, on K); cost scales with H."""
    out = {}
    for sid, sc in cfg["scenarios"].items():
        bud = {**cfg["budget"], **sc.get("budget", {})}
        paths = bud["b"] * bud["m"] + bud["m0"]
        out[sid] = paths * len(C0S) * tbar * int(sc.get("horizon", 120)) / 120 / workers / 86400
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--block", choices=["K", "E"], default="K")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--budget", type=int, nargs=3, default=None, help="B M M0, smoke runs only")
    a = ap.parse_args()
    sel, changed = frozen(), dirty()
    cfg = yaml.safe_load(CONFIG.read_text("utf-8"))
    st, gamma, budget = scenario(cfg, a.scenario, sel)
    if a.block == "E" and (changed or a.budget or _git("ls-files", str(CONFIG)) == ""):
        raise SystemExit("an E run needs a clean tree, the committed config and its own budget")
    b, m, m0 = a.budget or (budget["b"], budget["m"], budget["m0"])

    def sha(f: Path) -> str:
        return hashlib.sha256(f.read_bytes()).hexdigest()[:16]

    prov = {
        "git_hash": _git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
        "config_hash": sha(CONFIG),
        "script_sha256": sha(Path(__file__)),
        "freeze_sha256": sha(Path("config/experiments/phase6_selected.yaml")),
        "data_snapshot_hash": sha(Path("config/data_snapshot.yaml")),
        "model": st.model,
    }
    store = load_store(a.block)
    rs = RunState(store, st, POLICIES, C0S, ter_map(store.industries), load_scale(),
                  float(sel["k_block_length"]))  # fmt: skip
    jobs = seed_jobs(int(cfg["seed"]), b, m, m0)
    root = "secondary" if a.block == "E" else "smoke_secondary"
    out = a.out or Path(f"data/interim/phase6/{root}/{a.scenario}")
    run_jobs(rs, jobs, out, a.workers)
    w, bad, digest = assemble(out, len(jobs))
    summ = summarize(w, st, gamma, bool(cfg["scenarios"][a.scenario].get("sup_t", False)))
    if a.block == "E":
        log_rows(a.scenario, summ, prov, len(cfg["scenarios"]))  # rule 7: before any output
    reps = summ.pop("ce_reps")
    summ = {"scenario": a.scenario, "block": a.block, "provenance": prov | {"jobs_sha256": digest},
            "budget": {"b": b, "m": m, "m0": m0}, "ce_gamma": gamma, "c0": C0S,
            "policies": POLICIES, "zero_wealth_point": np.asarray(bad[0]).tolist(),
            "zero_wealth_reps": np.sum(bad[1:], axis=0).tolist(), **summ}  # fmt: skip
    dest = OUT if a.block == "E" else out
    dest.mkdir(parents=True, exist_ok=True)
    ce = np.concatenate([np.asarray(summ["ce"])[None], reps])  # job 0 = point estimate
    idx = pd.MultiIndex.from_product([range(len(ce)), POLICIES, C0S], names=["job", "policy", "c0"])
    pd.DataFrame({"ce": ce.ravel()}, idx).reset_index().to_parquet(
        dest / f"{a.scenario}_ce.parquet"
    )
    (dest / f"{a.scenario}.yaml").write_text(yaml.safe_dump(summ, sort_keys=False), "utf-8",
                                             newline="\n")  # fmt: skip
    print(f"{a.scenario}: {b + 1} jobs, sha {digest}, written to {dest}")


if __name__ == "__main__":
    main()
