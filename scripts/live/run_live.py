"""Phase 7 run: settle what is newly published, decide the next origin, rescore
(docs/math/live_record.md; batches l2-l3).

One call does, in order, as long as something can be done:
  settle  month n, when the vintage contains n and origin n - 1 is decided: store n's daily
          EUR returns (industries and _MKT) from this, the first vintage containing n.
  decide  origin m = last decided + 1 (the first: max(--first-origin, last complete month)),
          when the vintage contains m and month m is settled: refit the frozen walk-forward
          for test year m.year on F_m, form w* and Sigma, preview the 60 accounts' holdings for
          m + 1 at end-of-m prices. If the vintage already contains m + 1, the entry is
          marked late (condition (ii) of Proposition 1 fails; still needed for continuity).
Then live/scores.csv is rebuilt from the record. Network: only vintage.download, and only
without --offline.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "phase5"))
sys.path.insert(0, str(Path(__file__).parents[1] / "phase6"))
from confirmatory_e import frozen
from precompute_targets import compute_targets

from project.data.panel import Inputs, build
from project.evaluation.bundles import MARKET
from project.evaluation.harness import Setting
from project.evaluation.load import build_store, scenario_costs, ter_map
from project.live import record as R
from project.live import score as S
from project.live import vintage as V
from project.models import adapters as A
from project.models.walkforward import walk_forward
from project.policies.miqp import P4Params
from project.simulator.tax import load_scale

C0S, GAMMAS = (50.0, 500.0, 5000.0, 50000.0), (2.0, 5.0, 10.0)
POLICIES = ("P0", "P1", "P2", "P3", "P4")
FC_MODELS = ["M0_zero", "M3_ridge", "M5_lgbm"]
ACCOUNTS = [R.LiveAccount(p, c, g) for g in GAMMAS for c in C0S for p in POLICIES]


def setting(sel: dict[str, Any], gamma: float) -> Setting:
    """The frozen primary configuration (holdout_freeze.yaml) at risk profile gamma."""
    costs, s_p0 = scenario_costs("S1")
    f = sel["P4"]
    p4 = P4Params(K=int(f["K"]), p_min=float(f["p_min"]), no_rebuy=bool(f["no_rebuy"]),
                  time_limit=float(f["time_limit"]))  # fmt: skip
    params = {"P3": {"delta": float(sel["P3"]["delta"])}, "P4": {"params": p4}}
    return Setting(gamma=gamma, model="M5", a=100.0, costs=costs, p0_half_spread=s_p0,
                   params=params)  # fmt: skip


def frames(inp: Inputs, m: pd.Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel and long daily returns built from F_m only (vintage.restrict)."""
    panel, daily = build(V.restrict(inp, m))
    return panel, daily.reset_index()


def daily_block(df: pd.DataFrame, n: pd.Period, inds: list[str]) -> dict[str, Any]:
    wide = df.pivot_table(index="date", columns="asset", values="r_eur")[[*inds, MARKET]]
    blk = wide.loc[pd.DatetimeIndex(wide.index).to_period("M") == n]
    if blk.empty or blk.isna().any().any():
        raise ValueError(f"daily EUR returns of {n} are incomplete")
    return {"dates": [str(d.date()) for d in blk.index], "assets": [*inds, MARKET],
            "data": blk.to_numpy().tolist()}  # fmt: skip


def signals(inp: Inputs, m: pd.Period) -> dict[str, Any]:
    """Forecasts, w* per gamma and Sigma for origin m, by the frozen code on F_m."""
    panel, df = frames(inp, m)
    fc = pd.DataFrame({k: walk_forward(panel, [m.year], A.MODELS[k])[0] for k in FC_MODELS})
    fc = fc.loc[fc.index.get_level_values("month") == m].reset_index()
    targets = compute_targets(fc, df)
    store = build_store(pd.PeriodIndex([m + 1]), targets, fc, df)
    inds = store.industries
    m3 = fc.set_index("industry").loc[inds, "M3_ridge"]
    return {"industries": inds, "sigma": store.sigma[0].tolist(),
            "mu": {"M5_lgbm": store.mu["M5"][0].tolist(), "M0_zero": store.mu["M0"][0].tolist(),
                   "M3_ridge": m3.to_numpy().tolist()},
            "w_star": {f"{g:g}": store.w_star[("M5", g)][0].tolist() for g in GAMMAS}}  # fmt: skip


def preview(decides: list[dict[str, Any]], settles: list[dict[str, Any]],
            sel: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """Each account's holdings after the newest month's executions at end-of-month prices, its
    orders for that month, and P4's solver reports."""
    inds = decides[0]["industries"]
    m_next = pd.Period(decides[-1]["origin"], "M") + 1
    df = pd.concat([R.daily_frame(settles), R.placeholder(m_next, [*inds, MARKET])])
    ter, scale, out = ter_map(inds), load_scale(), {}
    orders, solver = {}, {}
    for a in ACCOUNTS:
        rep = R.replay(a, decides, df, setting(sel, a.gamma), ter, scale)
        out[a.key] = {"units": rep.holdings, "eur": rep.values, "cash": rep.cash}
        orders[a.key] = R.to_json(rep.decisions[-1])
        if rep.solver is not None:
            solver[a.key] = rep.solver
    return {"intended": out, "orders": orders, "solver": solver}


def cpu_model() -> str:
    """The processor that solved this month's P4 problems (their answers depend on it, §5)."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def step(rec_path: Path, inp: Inputs, folder: Path, first: pd.Period, sel: dict[str, Any]) -> bool:
    """Do one settle or decide if possible; return whether anything was appended."""
    rec = R.read(rec_path)
    dec = [e for e in rec if e["kind"] == "decide"]
    stl = [e for e in rec if e["kind"] == "settle"]
    last_c = V.last_complete(inp)
    base = {"vintage": folder.name, "last_complete": str(last_c), "code": git_head(),
            "committed_utc": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
    if dec:
        n = pd.Period(stl[-1]["month"], "M") + 1 if stl else pd.Period(dec[0]["origin"], "M") + 1
        if n <= pd.Period(dec[-1]["origin"], "M") + 1 and n <= last_c:
            panel, df = frames(inp, n)
            inds = dec[0]["industries"]
            blk = daily_block(df, n, inds)
            lab = panel.xs(n - 1, level="month")[A.TARGET].reindex(inds)  # frozen label of n - 1
            R.append(
                rec_path,
                base
                | {
                    "kind": "settle",
                    "month": str(n),
                    "daily_eur": blk,
                    "label": [None if pd.isna(x) else float(x) for x in lab],
                },
            )
            print(f"settled {n}")
            return True
    m = pd.Period(dec[-1]["origin"], "M") + 1 if dec else max(first, last_c)
    settled_through = pd.Period(stl[-1]["month"], "M") if stl else None
    if m > last_c or (dec and settled_through != m):
        return False
    entry = base | {"kind": "decide", "origin": str(m), "late": bool(last_c > m)} | signals(inp, m)
    entry |= preview([*dec, entry], stl, sel) | {"cpu": cpu_model()}
    R.append(rec_path, entry)
    print(f"decided origin {m}" + (" (late)" if entry["late"] else ""))
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("live"))
    ap.add_argument("--offline", type=Path, help="use this vintage folder, no download")
    ap.add_argument("--first-origin", default="2026-10")
    a = ap.parse_args()
    tau = datetime.now(UTC).strftime("%Y-%m-%d")
    folder = a.offline or V.download(tau, a.root / "vintages")
    inp, sel = V.load(folder), frozen()
    rec_path = a.root / "record.jsonl"
    if problems := R.verify_chain(rec_path):
        raise SystemExit(f"record chain broken: {problems}")
    appended = False
    while step(rec_path, inp, folder, pd.Period(a.first_origin, "M"), sel):
        appended = True
    if not appended and a.offline is None:  # keep only vintages that produced an entry
        shutil.rmtree(folder)
    rec = R.read(rec_path)
    if rec:
        inds = rec[0]["industries"]
        monthly, summary = S.accounts(rec, ACCOUNTS, lambda g: setting(sel, g), ter_map(inds),
                                      load_scale())  # fmt: skip
        for name, tab in (("ic", S.ic_table(rec)), ("monthly", monthly), ("summary", summary)):
            tab.to_csv(a.root / f"scores_{name}.csv", index=False, lineterminator="\n")
    print(f"record: {len(rec)} lines; last complete month {V.last_complete(inp)}")


if __name__ == "__main__":
    main()
