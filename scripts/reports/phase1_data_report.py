"""Numbers for docs/bias_report.md (Phase 1). Reads only holdout-guarded data.

Run:  python scripts/reports/phase1_data_report.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from project.data.holdout import guard_daily, read_holdout
from project.data.panel import load_panel

SAMPLE_START = pd.Period("1970-01", "M")
FEATURES = ["mom", "rev", "vol1", "vol12", "beta", "bm", "size", "nfirms"]


def main() -> None:
    panel = load_panel()
    months = pd.PeriodIndex(panel.index.get_level_values("month"))
    p = panel.loc[months >= SAMPLE_START]
    pm = pd.PeriodIndex(p.index.get_level_values("month"))
    print(
        f"## Sample\nfeature months {pm.min()} .. {pm.max()} ({pm.nunique()} months), rows {len(p)}"
    )

    n_t = p.groupby(level="month").size()
    print(f"N_t: min {n_t.min()} max {n_t.max()}; months with N_t < 49: {int((n_t < 49).sum())}")

    print("\n## Missing before imputation (share of U_t cells), and distribution")
    print("| feature | missing % | p1 | median | p99 |")
    print("|---|---:|---:|---:|---:|")
    for f in FEATURES:
        v = p[f].to_numpy(dtype=float)
        ok = v[~np.isnan(v)]
        q = np.percentile(ok, [1, 50, 99])
        print(f"| {f} | {np.isnan(v).mean() * 100:.2f} | {q[0]:.4f} | {q[1]:.4f} | {q[2]:.4f} |")

    lab = p["r_next_dm"]
    print(f"\n## Labels\nmissing demeaned labels: {int(lab.isna().sum())}")
    eur = p["label_is_eur"].groupby(level="month").first()
    print(f"first month with EUR label: {eur[eur == 1].index.min()}")

    daily = pd.read_parquet("data/processed/daily_eur.parquet").set_index("date")
    daily = guard_daily(daily, read_holdout(Path("config/data_snapshot.yaml")))
    d = daily.loc[daily.index >= pd.Timestamp("1999-01-01")]
    r_usd = d.pivot_table(index=d.index, columns="asset", values="r_usd")
    r_eur = d.pivot_table(index=d.index, columns="asset", values="r_eur")
    # pivot_table drops all-NaN days, so each frame gets its own month grouper.
    comp_usd = (1 + r_usd).groupby(pd.DatetimeIndex(r_usd.index).to_period("M")).prod() - 1
    comp_eur = (1 + r_eur).groupby(pd.DatetimeIndex(r_eur.index).to_period("M")).prod() - 1
    mm = panel.reset_index().pivot_table(index="month", columns="industry", values="r_next_eur")
    mm.index = pd.PeriodIndex(mm.index, freq="M") + 1  # label month
    common = mm.index.intersection(comp_eur.index)[1:]
    cols = [c for c in mm.columns if c in comp_eur.columns]
    diff = (mm.loc[common, cols] - comp_eur.loc[common, cols]).abs().to_numpy()
    print("\n## FX: monthly EUR label vs compounded daily EUR (guarded months)")
    pct = np.nanpercentile(diff, [50, 99]) * 1e4
    print(f"months {common.min()}..{common.max()}: median {pct[0]:.2f} bp, 99% {pct[1]:.2f} bp")
    m_usd = panel.reset_index().pivot_table(index="month", columns="industry", values="r_next_usd")
    m_usd.index = pd.PeriodIndex(m_usd.index, freq="M") + 1
    du = (m_usd.loc[common, cols] - comp_usd.loc[common, cols]).abs().to_numpy()
    pu = np.nanpercentile(du, [50, 99]) * 1e4
    print(f"same months, USD (French monthly vs daily construction): {pu[0]:.2f} / {pu[1]:.2f} bp")


if __name__ == "__main__":
    main()
