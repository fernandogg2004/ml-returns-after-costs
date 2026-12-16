"""6(h4h): the one holdout run (docs/math/diagnostics.md §7; prereg §7; evaluation.md §10).

Holdout H = bundle months 2023-10..2026-09, origins 2023-09..2026-08. One run, after
config/holdout_freeze.yaml is committed; H is opened only through open_holdout (the one flag).
  forecasts  the frozen Phase 3 walk-forward (return_forecasting.md §4) for test years
             2023-2026, models M0, M3, M5. The 2023 refit is the one Phase 3 used: its
             forecasts for 2023-01..2023-08 must reproduce experiments/phase3 exactly.
  Layer A    IC (NW t), R2_oos vs M0 and DM vs ridge for M5 on H (and IC, R2 for M3).
  Layer C    every policy P0-P4 at every C0 on the single realized 36-month path, primary
             configuration: W_T, fees, spreads, taxes, TWR, MWR, drawdown, TC. Descriptive.
  --smoke    the same pipeline on the last 36 months of E (2020-10..2023-09), H never
             opened, nothing logged; every forecast must then reproduce Phase 3.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
sys.path.insert(0, str(Path(__file__).parents[1] / "phase5"))
import realized_e as re_
from confirmatory_e import C0S, frozen
from precompute_targets import compute_targets

from project.data.holdout import FREEZE, guard_daily, open_holdout, read_holdout
from project.data.panel import load_panel
from project.evaluation.bundles import BundleStore
from project.evaluation.forecast_tests import diebold_mariano
from project.evaluation.inference import hac_mean_test, ic_series
from project.evaluation.load import build_store, ter_map
from project.evaluation.transfer import cap_weights, minvar_weights
from project.models import adapters as A
from project.models.walkforward import walk_forward
from project.simulator.tax import load_scale

FC_MODELS = ["M0_zero", "M3_ridge", "M5_lgbm"]
WINDOWS = {"H": ("2023-10", "2026-09"), "smoke": ("2020-10", "2023-09")}
TOL = 1e-10  # LightGBM runs deterministic, one thread (adapters.lightgbm)
SNAP, LOG = Path("config/data_snapshot.yaml"), Path("experiments/log.csv")
ACCESS = Path("experiments/holdout_access.log")
OUT = {"H": Path("experiments/phase6/holdout"), "smoke": Path("data/interim/phase6/smoke_holdout")}
LAST_PHASE3 = pd.Period("2023-08", "M")  # last committed Phase 3 forecast month


def window(kind: str) -> tuple[pd.PeriodIndex, pd.PeriodIndex, list[int]]:
    """Bundle months, origins (= months - 1) and the walk-forward test years covering them."""
    months = pd.period_range(*WINDOWS[kind], freq="M")
    origins = months - 1
    return months, origins, list(range(origins[0].year, origins[-1].year + 1))


def forecasts(panel: pd.DataFrame, origins: pd.PeriodIndex, years: list[int]) -> pd.DataFrame:
    """Walk-forward forecasts for ``years``, rows with feature month <= the last origin.

    Rows past the last origin (feature month M_end, no label) are dropped before fitting;
    they cannot enter any fit anyway, since the test block is the only one that reaches them.
    """
    months = pd.PeriodIndex(panel.index.get_level_values("month"))
    panel = panel.loc[months <= origins[-1]]
    fc = pd.DataFrame({m: walk_forward(panel, years, A.MODELS[m])[0] for m in FC_MODELS})
    fc[A.TARGET] = panel.loc[fc.index, A.TARGET]
    return fc


def check_overlap(fc: pd.DataFrame, committed: pd.DataFrame) -> int:
    """Rows also in experiments/phase3/forecasts.parquet must match to TOL; return their count.

    committed: that parquet as read (month as str). A mismatch means the refit rule is not
    reproduced, and the run stops before any holdout number is formed.
    """
    c = committed.assign(month=pd.PeriodIndex(committed["month"], freq="M"))
    c = c.set_index(["month", "industry"])
    common = fc.index.intersection(c.index)
    if common.empty:
        raise ValueError("no forecast row overlaps Phase 3: nothing pins the refit rule")
    for m in [*FC_MODELS, A.TARGET]:
        gap = float(np.max(np.abs(fc.loc[common, m].to_numpy() - c.loc[common, m].to_numpy())))
        if not gap <= TOL:
            raise ValueError(f"{m} differs from Phase 3 by {gap:.3g} on {len(common)} rows")
    return len(common)


def layer_a(fc: pd.DataFrame) -> dict[str, Any]:
    """Phase 3's Layer A on the given rows (all labelled): IC, R2_oos vs M0, DM vs ridge."""
    if fc[A.TARGET].isna().any():
        raise ValueError("Layer A rows must all have a label")
    y, months = fc[A.TARGET], fc.index.get_level_values("month").nunique()
    sse0 = float((y**2).sum())  # M0 forecasts zero
    out: dict[str, Any] = {"months": int(months), "rows": len(fc)}
    for m in ["M3_ridge", "M5_lgbm"]:
        ic = ic_series(fc, m, A.TARGET).dropna().to_numpy()
        mean, se, t, p2 = hac_mean_test(ic)
        out[m] = {"mean_ic": mean, "se": se, "t": t, "p_two_sided": p2,
                  "r2_vs_M0": 1 - float(((y - fc[m]) ** 2).sum()) / sse0}  # fmt: skip
    dm = diebold_mariano(y, fc["M3_ridge"], fc["M5_lgbm"])
    out["dm_M3_vs_M5"] = {k: float(v) for k, v in dm.items()}
    return out


def _init(store: BundleStore, sts: dict[str, Any], cap: np.ndarray) -> None:
    re_._W.update(block="H", store=store, ter=ter_map(store.industries), scale=load_scale(),
                  st=sts, cap=cap, mv=minvar_weights(store.sigma))  # fmt: skip


def layer_c(store: BundleStore, sel: dict[str, Any], cap: np.ndarray, workers: int) -> list[Any]:
    """realized_e.job on the whole window (index path 0..35, H = 36), primary run R0 only."""
    sts = re_.settings(sel, len(store.months), [])
    units = sorted([("R0", p, c) for p in re_.POLICIES for c in C0S], key=lambda u: u[1] != "P4")
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(store, sts, cap)) as ex:
        return list(ex.map(re_.job, units))


def log_rows(a: dict[str, Any], prim: dict[str, Any], prov: dict[str, str]) -> None:
    """Rule 7: every row before the summary is written. Purpose 'holdout', descriptive."""
    stamp, f = datetime.now(UTC).isoformat(timespec="seconds"), ";".join
    rows = [
        (
            m,
            "",
            "IC mean|t|p2|R2 vs M0",
            "|".join(f"{a[m][k]:.6g}" for k in ("mean_ic", "t", "p_two_sided", "r2_vs_M0")),
        )
        for m in ("M5_lgbm", "M3_ridge")
    ]
    dm = a["dm_M3_vs_M5"]
    rows.append(("M5_lgbm", "", "DM vs M3 mean|t|p1",
                 f"{dm['mean']:.6g}|{dm['t']:.6g}|{dm['p_one_sided']:.6g}"))  # fmt: skip
    for p, v in prim.items():
        met, cost = v["metrics"], v["costs"]
        rows.append(("M5", p, "W_T|paid", "|".join(f(f"{m[k]:.6g}" for m in met)
                                                   for k in ("wealth", "paid"))))  # fmt: skip
        rows.append(("M5", p, "fees|spread|taxes", "|".join(f(f"{c.get(k, float('nan')):.6g}"
                     for c in cost) for k in ("fees", "spread", "taxes"))))  # fmt: skip
        rows.append(("M5", p, "TWR|MWR|MDD", "|".join(f(f"{m[k]:.6g}" for m in met)
                                                     for k in ("twr", "mwr", "mdd"))))  # fmt: skip
        if p != "P0":
            rows.append(("M5", p, "TC cap|mv|cap target", "|".join(f(f"{x[k]:.6g}" for x in
                         v["tc"]) for k in ("cap", "mv", "cap_target"))))  # fmt: skip
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        for model, pol, metric, value in rows:
            wr.writerow([uuid.uuid4().hex[:12], stamp, prov["git_hash"], prov["freeze_sha256"],
                         prov["data_snapshot_hash"], "6", "holdout", "holdout",
                         "H:2023-10..2026-09", model, pol, "realized" if pol else "", metric,
                         value, "", "prereg §7; diagnostics.md §7; descriptive; grid C0 "
                         + f(f"{c:g}" for c in C0S)])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--repeat", default="", help="why H is opened again (disclosed in the log)")
    a = ap.parse_args()
    kind = "smoke" if a.smoke else "H"
    months, origins, years = window(kind)
    sel, snap = frozen(), read_holdout(SNAP)
    daily = pd.read_parquet("data/processed/daily_eur.parquet").set_index("date")
    if a.smoke:
        panel, df = load_panel(), guard_daily(daily, snap).reset_index()
    else:
        reason = open_holdout()  # the one flag: raises unless the freeze is committed and clean
        if ACCESS.exists() and "h4h holdout run" in ACCESS.read_text("utf-8") and not a.repeat:
            raise SystemExit("H was opened before; rerun only with --repeat REASON")
        reason += f"; repeat: {a.repeat}" if a.repeat else ""
        panel = load_panel(allow_holdout=True, reason=reason)
        df = guard_daily(daily, snap, allow=True, reason=reason).reset_index()
    fc = forecasts(panel, origins, years)
    n_overlap = check_overlap(fc, pd.read_parquet("experiments/phase3/forecasts.parquet"))
    if n_overlap != int((fc.index.get_level_values("month") <= LAST_PHASE3).sum()):
        raise ValueError("some re-fitted month up to 2023-08 is missing from Phase 3")
    fc_h = fc.loc[fc.index.get_level_values("month").isin(origins)]
    res_a = layer_a(fc_h)
    long = fc_h.reset_index()
    targets = compute_targets(long, df)
    store = build_store(months, targets, long, df)
    ps = panel.reset_index()[["month", "industry", "size", "nfirms"]]
    cap = cap_weights(ps.assign(month=ps["month"].astype(str)), list(origins), store.industries)
    rows = layer_c(store, sel, cap, a.workers)
    prim = re_.primary(rows)
    head = re_._git("rev-parse", "HEAD")
    prov = {"git_hash": head, "script_sha256": _sha(Path(__file__)), "data_snapshot_hash":
            _sha(SNAP), "freeze_sha256": _sha(FREEZE) if FREEZE.exists() else ""}  # fmt: skip
    if not a.smoke:
        log_rows(res_a, prim, prov)
    out = OUT[kind]
    out.mkdir(parents=True, exist_ok=True)
    long.assign(month=long["month"].astype(str)).to_parquet(out / "forecasts_h.parquet")
    targets.to_parquet(out / "targets_h.parquet", index=False)
    pd.DataFrame([{k: x[k] for k in ("policy", "c0")} | {"r": x["r"]} for x in rows]
                 ).to_parquet(out / "returns_h.parquet")  # fmt: skip
    res = {"window": kind, "months": f"{months[0]}..{months[-1]}", "spec": "diagnostics.md §7",
           "provenance": prov, "phase3_rows_reproduced": n_overlap, "max_fw_gap":
           float(targets["gap"].max()), "c0": C0S, "layer_a": res_a, "layer_c": prim}  # fmt: skip
    (out / "holdout.yaml").write_text(yaml.safe_dump(re_._plain(res), sort_keys=False), "utf-8",
                                      newline="\n")  # fmt: skip
    print(f"{kind}: {len(rows)} Layer C units, {n_overlap} Phase 3 rows reproduced -> {out}")


def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


if __name__ == "__main__":
    main()
