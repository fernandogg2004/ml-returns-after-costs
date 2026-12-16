"""Phase 2 analysis: confirmatory H1 and exploratory factor research (factor_research.md; D-004).

Confirmatory H1 (preregistration §6, as amended by D-004): for each characteristic k, two-sided
test of E[IC_k] = 0 on the sample O (feature months 2000-01 .. last pre-holdout month), Holm
across the 8 characteristics at FWER 0.05. Everything else is exploratory (BY q-values).

ICs use the raw characteristic, missing values dropped; by rank invariance (derivations D1) this
equals the Spearman IC of the rank score z without imputed cells. Targets: demeaned next-month
return (r_next_dm) for ICs and FM; USD next-month return for quintile portfolios and alphas
(factors are USD). Every reported test is appended to experiments/log.csv before printing.

Run:  python scripts/phase2/run_factor_research.py [--synthetic]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from project.data.currency import from_percent
from project.data.panel import load_panel
from project.data.parsers import french_section, parse_french, read_zip_text
from project.data.snapshot import load_manifest
from project.evaluation.fama_macbeth import fama_macbeth
from project.evaluation.inference import (
    benjamini_yekutieli,
    fixed_b_critical_value,
    hac_mean_test,
    holm,
    ic_series,
    nw_lag,
)
from project.evaluation.sorts import factor_alpha, mr_test, quintile_returns

FEATURES = ["mom", "rev", "vol1", "vol12", "beta", "bm", "size", "nfirms"]
O_START, PRE_START, PRE_END = (
    pd.Period("2000-01", "M"),
    pd.Period("1970-01", "M"),
    pd.Period("1999-12", "M"),
)
OUT = Path("experiments/phase2")
LOG = Path("experiments/log.csv")
LOG_FIELDS = [
    "run_id",
    "timestamp_utc",
    "git_hash",
    "config_hash",
    "data_snapshot_hash",
    "phase",
    "hypothesis",
    "purpose",
    "sample_block",
    "model",
    "policy",
    "scenario",
    "metric_name",
    "metric_value",
    "n_configs_in_family",
    "notes",
]


def provenance() -> dict[str, str]:
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True
    ).stdout.strip()
    script = Path(__file__).read_bytes()
    snap = Path("config/data_snapshot.yaml").read_bytes()
    return {
        "git_hash": git + ("-dirty" if dirty else ""),
        "config_hash": hashlib.sha256(script).hexdigest()[:16],
        "data_snapshot_hash": hashlib.sha256(snap).hexdigest()[:16],
    }


def log_rows(rows: list[dict[str, str]], prov: dict[str, str], dry: bool) -> None:
    if dry:
        return
    new = not LOG.exists() or LOG.stat().st_size == 0
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        if new:
            w.writeheader()
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        for r in rows:
            w.writerow(
                {"run_id": uuid.uuid4().hex[:12], "timestamp_utc": stamp, "phase": "2", **prov, **r}
            )


def block(panel: pd.DataFrame, start: pd.Period, end: pd.Period | None) -> pd.DataFrame:
    m = pd.PeriodIndex(panel.index.get_level_values("month"))
    keep = (m >= start) & ((m <= end) if end is not None else True)
    return panel.loc[keep]


def ic_table(p: pd.DataFrame, target: str, cv: float) -> pd.DataFrame:
    out = {}
    for f in FEATURES:
        ic = ic_series(p, f, target).dropna()
        if len(ic) < 12:  # too few months for HAC inference (only in short synthetic runs)
            out[f] = {"mean_ic": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "months": len(ic)}
            continue
        mean, se, t, pval = hac_mean_test(ic.to_numpy())
        rho1 = float(np.corrcoef(ic.to_numpy()[1:], ic.to_numpy()[:-1])[0, 1])
        out[f] = {
            "mean_ic": mean,
            "se": se,
            "t": t,
            "p": pval,
            "fixed_b_reject": abs(t) > cv,
            "ic_ir": mean / ic.std(ddof=1),
            "share_pos": float((ic > 0).mean()),
            "ar1": rho1,
            "months": len(ic),
        }
    return pd.DataFrame(out).T


def main(synthetic: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    if synthetic:
        panel = synthetic_panel()  # dry run: no real data touched
        o_start, pre = (
            pd.Period("2002-01", "M"),
            (pd.Period("2000-01", "M"), pd.Period("2001-12", "M")),
        )
    else:
        panel = load_panel()  # holdout-guarded
        o_start, pre = O_START, (PRE_START, PRE_END)
    o = block(panel, o_start, None)
    t_o = o.index.get_level_values("month").nunique()
    cv = fixed_b_critical_value((nw_lag(t_o) + 1) / t_o)

    # ---- Confirmatory H1 -------------------------------------------------------------
    h1 = ic_table(o, "r_next_dm", cv)
    h1["p_holm"] = holm(h1["p"].astype(float).tolist())
    h1["reject_holm_5pct"] = h1["p_holm"] < 0.05
    log_rows(
        [
            {
                "hypothesis": "H1",
                "purpose": "confirmatory",
                "sample_block": "O",
                "model": f,
                "metric_name": "mean_ic|t|p|p_holm",
                "metric_value": f"{r.mean_ic:.6f}|{r.t:.4f}|{r.p:.6f}|{r.p_holm:.6f}",
                "n_configs_in_family": "8",
                "notes": "two-sided, Holm (D-004)",
            }
            for f, r in h1.iterrows()
        ],
        prov,
        synthetic,
    )

    # ---- Exploratory ------------------------------------------------------------------
    explo: list[tuple[str, str, float]] = []  # (test name, detail, p)
    pre_ic = ic_table(block(panel, *pre), "r_next_dm", cv) if not synthetic else pd.DataFrame()
    explo += [(f"pre_ic:{f}", f"mean_ic={r.mean_ic:.4f}", float(r.p)) for f, r in pre_ic.iterrows()]

    fm_feats = [f"z_{f}" for f in FEATURES]
    fm = fama_macbeth(o, fm_feats, "r_next_dm")
    explo += [
        (f"fm:{c}", f"gamma={r['mean']:.5f}", float(r["p"]))
        for c, r in fm.summary.iterrows()
        if c != "const"
    ]

    factors = load_ff3() if not synthetic else None
    sorts = {}
    for f in FEATURES:
        q = quintile_returns(o, f, "r_next_usd").dropna()
        direction = 1.0 if h1.loc[f, "mean_ic"] >= 0 else -1.0
        j, p_mr = mr_test(q * direction, mean_block=round(len(q) ** (1 / 3)))
        ls = (q["Q5"] - q["Q1"]).rename("ls")
        ls.index = pd.PeriodIndex(ls.index, freq="M") + 1  # return month t+1
        a = factor_alpha(ls, factors) if factors is not None else {"alpha": np.nan, "p": np.nan}
        sorts[f] = {
            "ls_mean": ls.mean(),
            "mr_J": j,
            "mr_p": p_mr,
            "alpha_ff3": a["alpha"],
            "alpha_p": a["p"],
        }
        explo += [
            (f"mr:{f}", f"J={j:.5f}", p_mr),
            (f"alpha_ff3:{f}", f"a={a['alpha']:.5f}", a["p"]),
        ]
    sorts_df = pd.DataFrame(sorts).T

    decay = {}
    for h in range(1, 13):
        tgt = o["r_next_dm"].groupby(level="industry").shift(-(h - 1))
        ph = o.assign(target_h=tgt)
        decay[h] = {f: ic_series(ph, f, "target_h").dropna().mean() for f in FEATURES}
    decay_df = pd.DataFrame(decay).T

    q = benjamini_yekutieli([p for *_, p in explo if np.isfinite(p)])
    finite = [e for e in explo if np.isfinite(e[2])]
    explo_df = pd.DataFrame(finite, columns=["test", "detail", "p"]).assign(q_by=q)
    log_rows(
        [
            {
                "hypothesis": "phase2-exploratory",
                "purpose": "exploratory",
                "sample_block": "O|pre",
                "model": name,
                "metric_name": "p|q_by",
                "metric_value": f"{p:.6f}|{qq:.6f}",
                "n_configs_in_family": str(len(finite)),
                "notes": detail,
            }
            for (name, detail, p), qq in zip(finite, q, strict=True)
        ],
        prov,
        synthetic,
    )

    suffix = "_synthetic" if synthetic else ""
    for name, df in [
        ("h1_ic", h1),
        ("pre_ic", pre_ic),
        ("fm", fm.summary),
        ("sorts", sorts_df),
        ("ic_decay", decay_df),
        ("exploratory_tests", explo_df),
    ]:
        df.to_csv(OUT / f"{name}{suffix}.csv")
    fm.condition.describe().to_csv(OUT / f"fm_condition{suffix}.csv")
    print(f"T_O = {t_o}, fixed-b cv = {cv:.3f}, provenance = {prov}")
    print(h1.round(4).to_string())


def synthetic_panel(t: int = 144, n: int = 49, seed: int = 0) -> pd.DataFrame:
    """Dry-run panel with a planted signal: only `mom` predicts r_next (true Pearson ≈ 0.15)."""
    from project.features.normalize import rank_normalize

    rng = np.random.default_rng(seed)
    months = pd.period_range("2000-01", periods=t, freq="M")
    cols = [f"I{k:02d}" for k in range(n)]
    raw = {f: pd.DataFrame(rng.normal(size=(t, n)), index=months, columns=cols) for f in FEATURES}
    u = pd.DataFrame(True, index=months, columns=cols)
    z = {f: rank_normalize(raw[f], u) for f in FEATURES}
    r = 0.15 * raw["mom"] * 0.05 + rng.normal(0, 0.05, (t, n)) + rng.normal(0, 0.04, (t, 1))
    wide = {**raw, **{f"z_{f}": z[f] for f in FEATURES}, "r_next_usd": r}
    wide["r_next_dm"] = r.sub(r.mean(axis=1), axis=0)
    long = {k: v.stack(future_stack=True) for k, v in wide.items()}
    return pd.DataFrame(long).rename_axis(["month", "industry"])


def load_ff3() -> pd.DataFrame:
    raw = Path("data/raw")
    p = {e.source_id: raw / e.path for e in load_manifest(raw / "MANIFEST.yaml")}
    ff = from_percent(french_section(parse_french(read_zip_text(p["S3_ff3_monthly"])), None))
    return ff[["Mkt-RF", "SMB", "HML"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--synthetic", action="store_true", help="dry run on synthetic data; no logging"
    )
    main(ap.parse_args().synthetic)
