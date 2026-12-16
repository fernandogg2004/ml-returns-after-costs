"""6(h4e): accounting decomposition and TC distribution on R0's point-estimate paths
(docs/math/diagnostics.md §4 "Distribution", §5.1).

R0's M0 = 1,000 paths are rebuilt exactly (root seed of phase6_secondary.yaml, child 0, inner
paths on the actual block, H = 120): every W_T must equal R0's committed job_0.npz, which this
script checks before anything else. P0-P3 at every C0; §5.1 terms on all paths, mean monthly TC
(cap-weighted, min-variance, and the target's) on the first 200. A unit is one path.
  --smoke  K block, 4 paths, 2 C0, never logged
"""

from __future__ import annotations

import argparse
import csv
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from confirmatory_e import C0S, frozen
from coverage_study import _git
from realized_e import _W, _plain, _sha
from realized_e import _init as init_store
from secondary_e import CONFIG, scenario

from project.evaluation.harness import index_paths
from project.evaluation.realized import run_recorded
from project.evaluation.transfer import monthly_tc

OUT, LOG = Path("experiments/phase6/realized"), Path("experiments/log.csv")
RUN_OUTPUTS = (":(exclude)experiments/log.csv", ":(exclude)" + OUT.as_posix())
POLICIES, N_TC = ["P0", "P1", "P2", "P3"], 200
TERMS = ["paid", "gross_profit", "fees", "spread", "taxes", "wealth"]


def r0_paths(block_len: int, mean_block: float, m0: int, h: int) -> np.ndarray:
    cfg = yaml.safe_load(CONFIG.read_text("utf-8"))
    kid = np.random.SeedSequence(int(cfg["seed"])).spawn(1)[0]  # child 0 = the point estimate
    return index_paths(np.random.default_rng(kid), block_len, mean_block, m0, h, outer=False)


def job(u: tuple[int, list[int], list[float]]) -> list[dict[str, Any]]:
    j, idx, c0s = u
    s, st, out = _W["store"], _W["st"]["R0"], []
    for p in POLICIES:
        for c0 in c0s:
            rep = run_recorded(s, np.array(idx), p, c0, st, _W["ter"], _W["scale"])
            row: dict[str, Any] = {"j": j, "policy": p, "c0": c0, **rep.costs}
            if j < N_TC and p != "P0":
                tgt = s.w_star[(st.model, st.gamma)][idx]
                for b in ("cap", "mv"):
                    bench = _W[b][idx]
                    row[f"tc_{b}"] = float(
                        np.nanmean(monthly_tc(rep.weights, rep.mu, rep.sigma, bench))
                    )
                    row[f"tc_{b}_target"] = float(
                        np.nanmean(monthly_tc(tgt, rep.mu, rep.sigma, bench))
                    )
            out.append(row)
    return out


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    """Per policy, lists over C0: mean and 10/50/90% quantiles of each term and of the TCs."""
    out: dict[str, Any] = {}
    cols = TERMS + [c for c in df.columns if c.startswith("tc_")]
    for p, g in df.groupby("policy"):
        by = g.groupby("c0")
        out[str(p)] = {c: {"mean": by[c].mean().tolist(),
                           **{q: by[c].quantile(q).tolist() for q in (0.1, 0.5, 0.9)}}
                       for c in cols if g[c].notna().any()}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    changed = _git("status", "--porcelain", "--", ".", *RUN_OUTPUTS)
    if not a.smoke and changed:
        raise SystemExit("a logged run needs a clean tree")
    sel, cfg = frozen(), yaml.safe_load(CONFIG.read_text("utf-8"))
    block, c0s = ("K", C0S[3:5]) if a.smoke else ("E", C0S)
    st = scenario(cfg, "R0", sel)[0]
    init_store(block, {"R0": st})
    t, m0 = len(_W["store"].months), int(cfg["budget"]["m0"])
    paths = r0_paths(t, float(sel["k_block_length"]), m0, st.horizon)[: 4 if a.smoke else m0]
    units = [(j, row.tolist(), c0s) for j, row in enumerate(paths)]
    with ProcessPoolExecutor(a.workers, initializer=init_store, initargs=(block, {"R0": st})) as ex:
        df = pd.DataFrame([r for rows in ex.map(job, units) for r in rows])
    if not a.smoke:  # the paths are R0's: W_T must match its committed point-estimate job
        with np.load("data/interim/phase6/secondary/R0/job_0.npz") as z:
            ref = z["arr_0"]  # (policy, c0, path)
        got = df.pivot_table(index=["policy", "c0"], columns="j", values="wealth").to_numpy()
        if not np.array_equal(got, ref.reshape(got.shape)):
            raise SystemExit("rebuilt paths do not reproduce R0's point-estimate wealth")
    summ = summarize(df)
    prov = {"git_hash": _git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
            "config_hash": _sha(CONFIG), "script_sha256": _sha(Path(__file__)),
            "data_snapshot_hash": _sha(Path("config/data_snapshot.yaml"))}  # fmt: skip
    if not a.smoke:
        log_rows(summ, prov)
    dest = Path("data/interim/phase6/smoke_r0_paths") if a.smoke else OUT
    dest.mkdir(parents=True, exist_ok=True)
    res = {"spec": "docs/math/diagnostics.md §4, §5.1", "provenance": prov, "c0": c0s,
           "paths": len(paths), "tc_paths": min(N_TC, len(paths)), "by_policy": summ}  # fmt: skip
    (dest / "r0_paths.yaml").write_text(yaml.safe_dump(_plain(res), sort_keys=False), "utf-8",
                                        newline="\n")  # fmt: skip
    df.to_parquet(dest / "r0_paths.parquet")
    print(f"R0 paths: {len(paths)} paths written to {dest}")


def log_rows(summ: dict[str, Any], prov: dict[str, str]) -> None:
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for p, v in summ.items():
            rows = [
                (
                    "descriptive",
                    "mean paid|G|fees|spread|taxes|W",
                    "|".join(f(f"{x:.6g}" for x in v[c]["mean"]) for c in TERMS),
                )
            ]
            if "tc_cap" in v:
                rows.append(
                    (
                        "diagnostic",
                        "TC cap q10|q50|q90",
                        "|".join(f(f"{x:.6g}" for x in v["tc_cap"][q]) for q in (0.1, 0.5, 0.9)),
                    )
                )
            for purpose, metric, value in rows:
                wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                             prov["data_snapshot_hash"], "6", "h4", purpose, "E:2012-01..2023-09",
                             "M5", p, "R0 paths", metric, value, "",
                             "diagnostics.md §4-5.1; R0 point paths"])  # fmt: skip


if __name__ == "__main__":
    main()
