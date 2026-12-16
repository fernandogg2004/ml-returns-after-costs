"""6(h4e): diagnostics on the realized path of a block (docs/math/diagnostics.md §0, §2-§4, §6).

Every policy runs once on the actual chronology (index path 0..T-1, H = T), primary
configuration with the frozen P3 and P4, at every C0 of the grid. Descriptive, one draw.
  E  P0-P4: TWR, MWR, drawdown, costs, the 2020 and 2022 windows, monthly TC; and P0-P3 under
     each secondary scenario of phase6_secondary.yaml (horizon scenarios coincide with R0 at
     H = T and are skipped), whose active SRs give V for the DSR (decision 3). N comes from
     the log (count_trials) and is logged first.
  K  P0-P4 for the 2008 window only, labelled in-sample (decision 4).
  --smoke  a few C0 and scenarios, never logged, output under data/interim/phase6/smoke_realized
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import p4_e
from confirmatory_e import C0S, frozen
from coverage_study import _git
from secondary_e import CONFIG, scenario

from project.evaluation.harness import Setting
from project.evaluation.load import load_store, ter_map
from project.evaluation.realized import metrics, returns, run_recorded, window
from project.evaluation.sharpe import count_trials, dsr, lo_annual_sr, psr, sharpe_stats
from project.evaluation.transfer import cap_weights, minvar_weights, monthly_tc
from project.simulator.tax import load_scale

OUT, LOG = Path("experiments/phase6/realized"), Path("experiments/log.csv")
RUN_OUTPUTS = (":(exclude)experiments/log.csv", ":(exclude)" + OUT.as_posix())
WINDOWS = {"E": {"2020": ("2020-02", "2020-04"), "2022": ("2022-01", "2022-12")},
           "K": {"2008": ("2007-10", "2009-03")}, "H": {}}  # fmt: skip  # H: holdout_h.py
POLICIES, ACTIVE = ["P0", "P1", "P2", "P3", "P4"], ["P1", "P2", "P3", "P4"]
# R0 is the primary run; horizons coincide with it at H = T; the Shapley subsets (h4f) came
# after the logged run and are not h3 configurations, so V stays over the h3 set (§6)
SKIP = {"R0", "h24", "h60", "h240", "fs0", "ft0", "st0", "off0"}
_W: dict[str, Any] = {}


def settings(sel: dict[str, Any], t: int, scen: list[str]) -> dict[str, Setting]:
    cfg = yaml.safe_load(CONFIG.read_text("utf-8"))
    p4 = p4_e.setting(sel).params["P4"]
    st = {sid: replace(scenario(cfg, sid, sel)[0], horizon=t) for sid in ["R0", *scen]}
    st["R0"] = replace(st["R0"], params={**st["R0"].params, "P4": p4})
    return st


def _init(block: str, sts: dict[str, Setting]) -> None:
    s = load_store(block)
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["month", "industry",
                                                                     "size", "nfirms"])  # fmt: skip
    _W.update(block=block, store=s, ter=ter_map(s.industries), scale=load_scale(), st=sts,
              cap=cap_weights(panel, [m - 1 for m in s.months], s.industries),
              mv=minvar_weights(s.sigma))  # fmt: skip


def job(u: tuple[str, str, float]) -> dict[str, Any]:
    sid, name, c0 = u
    s, st = _W["store"], _W["st"][sid]
    rep = run_recorded(s, np.arange(len(s.months)), name, c0, st, _W["ter"], _W["scale"])
    out: dict[str, Any] = {"sid": sid, "policy": name, "c0": c0, "r": returns(rep).tolist(),
                           "violation": rep.violation, "metrics": metrics(rep),
                           "costs": rep.costs,
                           "cash_share": float(rep.cash_share.mean())}  # fmt: skip
    if sid == "R0":
        out["windows"] = {k: window(rep, *v) for k, v in WINDOWS[_W["block"]].items()}
        if name != "P0":
            target = s.w_star[(st.model, st.gamma)]
            tc = {b: monthly_tc(rep.weights, rep.mu, rep.sigma, _W[b]) for b in ("cap", "mv")}
            tc |= {
                f"{b}_target": monthly_tc(target, rep.mu, rep.sigma, _W[b]) for b in ("cap", "mv")
            }
            out["tc"] = {k: float(np.nanmean(v)) for k, v in tc.items()}
    return out


def sharpe_block(rows: list[dict[str, Any]], n_trials: int, n_all: int) -> dict[str, Any]:
    """§6 per active policy and C0 (primary run), V per C0 over every active configuration."""
    r = {(x["sid"], x["policy"], x["c0"]): np.array(x["r"]) for x in rows}
    act = [(sid, p) for sid, p, c in r if p != "P0" and c == C0S[0]]
    out: dict[str, Any] = {"n_trials": n_trials, "n_all": n_all, "v": {}, "by_policy": {}}
    for c0 in sorted({k[2] for k in r}):
        srs = [sharpe_stats(r[(sid, p, c0)] - r[(sid, "P0", c0)])["sr"] for sid, p in act]
        out["v"][c0] = float(np.var(srs, ddof=1))
    for p in ACTIVE:
        out["by_policy"][p] = []
        for c0 in sorted(out["v"]):
            d = r[("R0", p, c0)] - r[("R0", "P0", c0)]
            s = sharpe_stats(d)
            mom = (s["t"], s["skew"], s["kurt"])
            out["by_policy"][p].append({
                "c0": c0, **s, "ir": float(np.sqrt(12) * s["sr"]), "lo_ir": lo_annual_sr(d),
                "ac1": float(np.corrcoef(d[1:], d[:-1])[0, 1]),
                "psr": psr(s["sr"], 0.0, *mom),
                "dsr": dsr(s["sr"], *mom, n_trials, out["v"][c0]),
                "dsr_v_null": dsr(s["sr"], *mom, n_trials, 1 / (s["t"] - 1)),
                "dsr_n_all": dsr(s["sr"], *mom, n_all, out["v"][c0]),
            })  # fmt: skip
    return out


def primary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per policy, lists over C0: metrics, costs, windows and mean TC of the primary run."""
    out: dict[str, Any] = {}
    for p in POLICIES:
        mine = sorted((x for x in rows if x["sid"] == "R0" and x["policy"] == p),
                      key=lambda x: x["c0"])  # fmt: skip
        out[p] = {
            k: [x.get(k) for x in mine]
            for k in ("c0", "metrics", "costs", "windows", "tc", "cash_share", "violation")
        }
    return out


def log_rows(block: str, summ: dict[str, Any], prov: dict[str, str]) -> None:
    """Rule 7: every row before the summary is written (diagnostics.md §9)."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    sample = {"E": "E:2012-01..2023-09", "K": "K:2000-02..2011-12 (in-sample)"}[block]
    rows: list[tuple[str, str, str, str, str]] = []
    if "sharpe" in summ:
        rows.append(("trial-count", "", "N|N_all", f"{summ['sharpe']['n_trials']}|"
                     f"{summ['sharpe']['n_all']}", "count_trials, before any DSR"))  # fmt: skip
    for p, v in summ["primary"].items():
        if block == "E":
            rows.append(
                (
                    "descriptive",
                    p,
                    "TWR|MWR|MDD",
                    "|".join(f(f"{m[k]:.6g}" for m in v["metrics"]) for k in ("twr", "mwr", "mdd")),
                    "realized",
                )
            )
        for w in WINDOWS[block]:
            rows.append(
                (
                    "descriptive",
                    p,
                    f"window {w} cum|mdd",
                    "|".join(f(f"{x[w][k]:.6g}" for x in v["windows"]) for k in ("cum", "mdd")),
                    "realized",
                )
            )
        if p != "P0" and block == "E":
            rows.append(
                (
                    "diagnostic",
                    p,
                    "TC cap|mv|cap target",
                    "|".join(
                        f(f"{x[k]:.6g}" for x in v["tc"]) for k in ("cap", "mv", "cap_target")
                    ),
                    "§4",
                )
            )
            sh = summ["sharpe"]["by_policy"][p]
            rows.append(
                (
                    "diagnostic",
                    p,
                    "PSR|DSR|IR",
                    "|".join(f(f"{x[k]:.6g}" for x in sh) for k in ("psr", "dsr", "ir")),
                    "§6",
                )
            )
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for purpose, pol, metric, value, note in rows:
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["config_hash"],
                         prov["data_snapshot_hash"], "6", "h4", purpose, sample, "M5", pol,
                         "realized", metric, value, "", f"diagnostics.md; {note}; grid C0 "
                         + f(f"{c:g}" for c in C0S)])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["E", "K"], default="E")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    changed = _git("status", "--porcelain", "--", ".", *RUN_OUTPUTS)
    if not a.smoke and changed:
        raise SystemExit("a logged run needs a clean tree")
    sel, cfg = frozen(), yaml.safe_load(CONFIG.read_text("utf-8"))
    scen = [] if a.block == "K" else [s for s in cfg["scenarios"] if s not in SKIP]
    c0s = C0S[3:5] if a.smoke else C0S
    scen = scen[:2] if a.smoke else scen
    t = len(load_store(a.block).months)
    sts = settings(sel, t, scen)
    units = [("R0", p, c) for p in POLICIES for c in c0s]
    units += [(sid, p, c) for sid in scen for p in POLICIES[:4] for c in c0s]
    units.sort(key=lambda u: u[1] != "P4")  # the slow P4 units first
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.block, sts)) as ex:
        rows = list(ex.map(job, units))
    log = pd.read_csv(LOG)
    n_all = len(log[["phase", "hypothesis", "model", "policy", "scenario"]].drop_duplicates())
    summ: dict[str, Any] = {"primary": primary(rows)}
    if a.block == "E":
        summ["sharpe"] = sharpe_block(rows, count_trials(log), n_all)
    prov = {"git_hash": _git("rev-parse", "HEAD") + ("-dirty" if changed else ""),
            "config_hash": _sha(CONFIG), "script_sha256": _sha(Path(__file__)),
            "freeze_sha256": _sha(Path("config/experiments/phase6_selected.yaml")),
            "data_snapshot_hash": _sha(Path("config/data_snapshot.yaml"))}  # fmt: skip
    if not a.smoke:
        log_rows(a.block, summ, prov)
    dest = Path("data/interim/phase6/smoke_realized") if a.smoke else OUT
    dest.mkdir(parents=True, exist_ok=True)
    res = {"block": a.block, "spec": "docs/math/diagnostics.md", "provenance": prov,
           "c0": c0s, "scenarios_for_v": scen, "units": len(units), **summ}  # fmt: skip
    (dest / f"realized_{a.block}.yaml").write_text(
        yaml.safe_dump(_plain(res), sort_keys=False), "utf-8", newline="\n"
    )
    pd.DataFrame([{k: x[k] for k in ("sid", "policy", "c0")} | {"r": x["r"]} for x in rows]
                 ).to_parquet(dest / f"realized_{a.block}_returns.parquet")  # fmt: skip
    print(f"realized {a.block}: {len(units)} units written to {dest}")


def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


def _plain(x: Any) -> Any:
    """YAML-safe: numpy scalars to Python floats, dict keys to str."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    return float(x) if isinstance(x, np.floating | np.integer) else x


if __name__ == "__main__":
    main()
