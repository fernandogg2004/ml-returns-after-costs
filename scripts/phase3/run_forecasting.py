"""Phase 3 analysis: walk-forward forecasts M0-M5, H1-model, H2 and secondary diagnostics.

Confirmatory (preregistration §6; return_forecasting.md §6):
  H1-model  one-sided t-test of E[IC] > 0 for the M3 (ridge) and M5 (LightGBM) forecasts,
            NW + fixed-b, Holm across the 2.
  H2        one-sided DM: M5 has lower monthly cross-sectional MSE than M3, and than M4;
            Holm across the 2.
Reported separately: Clark-West, M2 (OLS-3) nested in the M3 feature set.
Exploratory: R2_oos vs M0 and M1, MCS over M0-M5, DM on 2000-2011 / 2012-2023 halves,
prediction stability, and how often tuning selected a grid boundary.
Out-of-sample forecasts are saved for later phases (policies use them).

Run:  python scripts/phase3/run_forecasting.py [--synthetic]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from project.data.panel import load_panel
from project.evaluation.forecast_tests import (
    clark_west,
    diebold_mariano,
    model_confidence_set,
    monthly_loss,
)
from project.evaluation.inference import (
    benjamini_yekutieli,
    fixed_b_critical_value,
    hac_mean_test,
    holm,
    ic_series,
    nw_lag,
)
from project.models import adapters as A
from project.models.walkforward import walk_forward

OUT = Path("experiments/phase3")
LOG = Path("experiments/log.csv")
YEARS = list(range(2000, 2024))
LOG_FIELDS = [
    "run_id", "timestamp_utc", "git_hash", "config_hash", "data_snapshot_hash", "phase",
    "hypothesis", "purpose", "sample_block", "model", "policy", "scenario", "metric_name",
    "metric_value", "n_configs_in_family", "notes",
]  # fmt: skip


def _run(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def provenance() -> dict[str, str]:
    run = _run
    dirty = "-dirty" if run("git", "status", "--porcelain") else ""
    return {
        "git_hash": run("git", "rev-parse", "HEAD") + dirty,
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(
            Path("config/data_snapshot.yaml").read_bytes()
        ).hexdigest()[:16],
    }


def log_rows(rows: list[dict[str, str]], prov: dict[str, str], dry: bool) -> None:
    if dry:
        return
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        for r in rows:
            w.writerow(
                {"run_id": uuid.uuid4().hex[:12], "timestamp_utc": stamp, "phase": "3", **prov, **r}
            )


def synthetic_panel(seed: int = 0) -> pd.DataFrame:
    """1970-2003, 49 industries; planted signal: mu = 0.004 z_mom + 0.004 sign(z_rev) z_bm."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("1970-01", "2003-12", freq="M")
    idx = pd.MultiIndex.from_product(
        [months, [f"I{k:02d}" for k in range(49)]], names=["month", "industry"]
    )
    n = len(idx)
    df = pd.DataFrame({f"z_{c}": rng.uniform(-1, 1, n) for c in A.CHARS}, index=idx)
    for c in ["vol12", "beta", "bm", "size", "nfirms"]:
        df[f"miss_{c}"] = 0.0
    for c in ["term", "def", "mvol"]:
        df[c] = np.repeat(rng.normal(size=len(months)), 49)
    mu = 0.004 * df["z_mom"] + 0.004 * np.sign(df["z_rev"]) * df["z_bm"]
    r = mu + rng.normal(0, 0.05, n) + np.repeat(rng.normal(0, 0.04, len(months)), 49)
    df[A.TARGET] = r - r.groupby(level="month").transform("mean")
    return df


def boundary_share(info: dict[int, dict[str, object]], model: str) -> float:
    """Share of refit years whose selected hyperparameter is at the edge of its grid."""
    hits = []
    for meta in info.values():
        p = meta.get("param")
        if model == "M3_ridge":
            hits.append(p in (A.RIDGE_GRID[0], A.RIDGE_GRID[-1]))
        elif model == "M5_lgbm":
            hits.append(meta.get("trees") in (1, 2000))
    return float(np.mean(hits)) if hits else float("nan")


def main(synthetic: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    panel = synthetic_panel() if synthetic else load_panel()  # real data: holdout-guarded
    years = [2000, 2001, 2002, 2003] if synthetic else YEARS
    suffix = "_synthetic" if synthetic else ""

    forecasts, infos = {}, {}
    for name, fn in A.MODELS.items():
        forecasts[name], infos[name] = walk_forward(panel, years, fn)
        print(f"{name}: {len(forecasts[name])} forecasts")
    fc = pd.DataFrame(forecasts)
    fc[A.TARGET] = panel.loc[fc.index, A.TARGET]
    fc = fc.dropna(subset=[A.TARGET])  # the last test month has no label
    fc.reset_index().assign(month=lambda d: d["month"].astype(str)).to_parquet(
        OUT / f"forecasts{suffix}.parquet"
    )
    y = fc[A.TARGET]
    t_months = fc.index.get_level_values("month").nunique()
    b = (nw_lag(t_months) + 1) / t_months
    cv1 = fixed_b_critical_value(b, alpha=0.10)  # one-sided 5% = two-sided 10% (symmetric limit)

    # ---- Confirmatory -----------------------------------------------------------------
    h1 = {}
    for m in ["M3_ridge", "M5_lgbm"]:
        ic = ic_series(fc, m, A.TARGET).dropna().to_numpy()
        mean, se, t, _ = hac_mean_test(ic)
        h1[m] = {
            "mean_ic": mean,
            "se": se,
            "t": t,
            "months": len(ic),
            "p_one_sided": 0.5 * math.erfc(t / math.sqrt(2.0)),
            "fixed_b_reject_5pct": t > cv1,
        }
    h1_df = pd.DataFrame(h1).T
    h1_df["p_holm"] = holm(h1_df["p_one_sided"].astype(float).tolist())
    h2 = {f"{a}_vs_M5": diebold_mariano(y, fc[a], fc["M5_lgbm"]) for a in ["M3_ridge", "M4_enet"]}
    h2_df = pd.DataFrame(h2).T
    h2_df["p_holm"] = holm(h2_df["p_one_sided"].astype(float).tolist())
    cw = pd.Series(clark_west(y, fc["M2_ols3"], fc["M3_ridge"]), name="M2_in_M3")
    log_rows(
        [
            {
                "hypothesis": "H1-model",
                "purpose": "confirmatory",
                "sample_block": "O",
                "model": m,
                "metric_name": "mean_ic|t|p1|p_holm",
                "metric_value": f"{r.mean_ic:.6f}|{r.t:.4f}|{r.p_one_sided:.6f}|{r.p_holm:.6f}",
                "n_configs_in_family": "2",
                "notes": "one-sided IC>0, Holm",
            }
            for m, r in h1_df.iterrows()
        ]
        + [
            {
                "hypothesis": "H2",
                "purpose": "confirmatory",
                "sample_block": "O",
                "model": k,
                "metric_name": "dm_mean|t|p1|p_holm",
                "metric_value": f"{r['mean']:.3e}|{r.t:.4f}|{r.p_one_sided:.6f}|{r.p_holm:.6f}",
                "n_configs_in_family": "2",
                "notes": "one-sided DM, Holm",
            }
            for k, r in h2_df.iterrows()
        ]
        + [
            {
                "hypothesis": "H2-aux",
                "purpose": "reported-separately",
                "sample_block": "O",
                "model": "M2_in_M3",
                "metric_name": "cw_t|p1",
                "metric_value": f"{cw['t']:.4f}|{cw['p_one_sided']:.6f}",
                "n_configs_in_family": "1",
                "notes": "Clark-West",
            }
        ],
        prov,
        synthetic,
    )

    # ---- Exploratory ------------------------------------------------------------------
    models = list(A.MODELS)
    sse = {m: float(((y - fc[m]) ** 2).sum()) for m in models}
    r2 = pd.DataFrame(
        {
            "r2_vs_M0": {m: 1 - sse[m] / sse["M0_zero"] for m in models},
            "r2_vs_M1": {m: 1 - sse[m] / sse["M1_histmean"] for m in models},
        }
    )
    losses = pd.DataFrame({m: monthly_loss(y, fc[m]) for m in models})
    mcs = model_confidence_set(losses)
    months = pd.PeriodIndex(fc.index.get_level_values("month"))
    halves = {}
    for label, mask in [("2000-2011", months.year <= 2011), ("2012-2023", months.year >= 2012)]:
        sub = fc.loc[mask]
        if sub.index.get_level_values("month").nunique() >= 12:
            halves[label] = diebold_mariano(sub[A.TARGET], sub["M3_ridge"], sub["M5_lgbm"])
    stability = {}
    for m in ["M2_ols3", "M3_ridge", "M4_enet", "M5_lgbm"]:
        wide = fc[m].unstack("industry")
        rho = [wide.iloc[k].rank().corr(wide.iloc[k - 1].rank()) for k in range(1, len(wide))]
        stability[m] = float(np.nanmean(rho))
    boundary = {m: boundary_share(infos[m], m) for m in ["M3_ridge", "M5_lgbm"]}
    explo = [(f"dm_half:{k}", float(v["p_one_sided"])) for k, v in halves.items()]
    q = benjamini_yekutieli([p for _, p in explo]) if explo else []
    log_rows(
        [
            {
                "hypothesis": "phase3-exploratory",
                "purpose": "exploratory",
                "sample_block": "O",
                "model": n,
                "metric_name": "p1|q_by",
                "metric_value": f"{p:.6f}|{qq:.6f}",
                "n_configs_in_family": str(len(explo)),
                "notes": "",
            }
            for (n, p), qq in zip(explo, q, strict=True)
        ]
        + [
            {
                "hypothesis": "phase3-tuning",
                "purpose": "trial-count",
                "sample_block": "validation",
                "model": "M3+M4+M5",
                "metric_name": "configs_per_refit|refits",
                "metric_value": f"76|{len(years)}",
                "n_configs_in_family": str(76 * len(years)),
                "notes": f"lightgbm {lightgbm.__version__}",
            }
        ],
        prov,
        synthetic,
    )

    for name, df in [
        ("h1_model", h1_df),
        ("h2_dm", h2_df),
        ("cw", cw.to_frame()),
        ("r2_oos", r2),
        ("mcs", mcs.to_frame()),
        ("dm_halves", pd.DataFrame(halves).T),
        ("stability", pd.Series(stability, name="mean_rank_autocorr").to_frame()),
        ("grid_boundary", pd.Series(boundary, name="share_at_edge").to_frame()),
    ]:
        df.to_csv(OUT / f"{name}{suffix}.csv")
    meta_rows = [
        {"model": m, "year": yr, **{k: str(v) for k, v in meta.items() if k != "split"}}
        for m in ["M3_ridge", "M4_enet", "M5_lgbm"]
        for yr, meta in infos[m].items()
    ]
    pd.DataFrame(meta_rows).to_csv(OUT / f"tuning{suffix}.csv", index=False)
    print(f"T = {t_months}, fixed-b one-sided 5% cv = {cv1:.3f}, provenance = {prov}")
    print(
        h1_df.round(4).to_string(), "\n", h2_df.round(5).to_string(), "\n", r2.round(5).to_string()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--synthetic", action="store_true", help="dry run on synthetic data; no logging"
    )
    main(ap.parse_args().synthetic)
