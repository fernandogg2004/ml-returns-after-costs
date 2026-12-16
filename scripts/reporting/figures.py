"""Phase 8 figures and tables, read only from committed outputs.

Every figure is one function fig_<name>(out_dir) -> list of written paths. No number is
computed here that a result note does not already report: the functions rescale (to a share
of the amount paid C0 + H a) and plot. Writes PDF (paper) and PNG (README) to paper/figures/.

Run:  python scripts/reporting/figures.py [--only NAME ...]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure

from project.evaluation.inference import ic_series
from project.models.adapters import TARGET

ROOT = Path(__file__).parents[2]
OUT = ROOT / "paper" / "figures"
CONF = ROOT / "experiments/phase6/confirmatory.yaml"
SEC = ROOT / "experiments/phase6/secondary"
SHAP = ROOT / "experiments/phase6/shapley/shapley.yaml"
R0P = ROOT / "experiments/phase6/realized/r0_paths.yaml"
FC3 = ROOT / "experiments/phase3/forecasts.parquet"
FCH = ROOT / "experiments/phase6/holdout/forecasts_h.parquet"
RET_E = ROOT / "experiments/phase6/realized/realized_E_returns.parquet"
RET_H = ROOT / "experiments/phase6/holdout/returns_h.parquet"
# h3 scenarios in the order of the secondary note; fs0, ft0, st0, off0 are Shapley subsets only
SCENARIOS = [
    "R0",
    "g2",
    "g10",
    "a50",
    "a250",
    "h24",
    "h60",
    "h240",
    "f0",
    "f2",
    "fplan1",
    "day16",
    "s0",
    "s2",
    "s3",
    "taxoff",
    "o1b",
    "o2b",
    "o3b",
    "tmoff",
    "voi",
    "kelly",
]
H, A = 120, 100.0  # primary horizon (months) and contribution (EUR), evaluation.md §6.1
COLORS = {"P0": "0.45", "P1": "#c0392b", "P2": "#2471a3", "P3": "#1e8449", "P4": "#7d3c98"}
LABELS = {"P2-P0": "P2 − P0 (H4)", "P3-P0": "P3 − P0 (H4)", "P3-P1": "P3 − P1 (H5)"}


def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                         "savefig.bbox": "tight"})  # fmt: skip


def load(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(path.read_text("utf-8"))
    return out


def paid(c0: np.ndarray, h: int = H, a: float = A) -> np.ndarray:
    """Amount paid in over the horizon, C0 + H a (the denominator of every share)."""
    return c0 + h * a


def save(fig: Figure, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p, metadata={"CreationDate": None} if p.suffix == ".pdf" else None)
    plt.close(fig)
    return paths


def fig_delta(out: Path = OUT) -> list[Path]:
    """Headline: Delta-hat(C0) with simultaneous bands, as a share of the amount paid."""
    r = load(CONF)
    c0 = np.array(r["c0"], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharex=True)
    for ax, (key, lab) in zip(axes, LABELS.items(), strict=True):
        c = r["comparisons"][key]
        sh = 100 / paid(c0)
        col = COLORS[key[:2]]
        band = f"simultaneous band, {1 - c['alpha']:.3g}"
        lo, hi = np.array(c["lower"]) * sh, np.array(c["upper"]) * sh
        ax.fill_between(c0, lo, hi, color=col, alpha=0.2, lw=0, label=band)
        ax.plot(c0, np.array(c["delta"]) * sh, "o-", color=col, ms=3, label="point estimate")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(lab)
        ax.set_xlabel("initial capital C₀ (EUR)")
    axes[0].set_ylabel("ΔCE, % of amount paid")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    return save(fig, out, "delta_bands")


def fig_ce(out: Path = OUT) -> list[Path]:
    """CE of each policy (point estimate) as a share of the amount paid, against C0."""
    r = load(CONF)
    c0 = np.array(r["c0"], dtype=float)
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for p, ce in zip(r["policies"], r["ce"], strict=True):
        ax.plot(c0, np.array(ce) / paid(c0), "o-", ms=3, color=COLORS[p], label=p)
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("initial capital C₀ (EUR)")
    ax.set_ylabel("CE / amount paid (γ = 5)")
    ax.legend(frameon=False, ncol=2)
    return save(fig, out, "ce_by_policy")


def fig_crossings(out: Path = OUT) -> list[Path]:
    """Share of bootstrap replicates whose Delta curve crosses 0 never, once, or more."""
    r = load(CONF)
    keys, cats = list(LABELS), ["0", "1", ">=2"]
    shares = np.array([[r["comparisons"][k]["crossings"][c] for c in cats] for k in keys])
    fig, ax = plt.subplots(figsize=(4.5, 2.2))
    left = np.zeros(len(keys))
    for j, (cat, g) in enumerate(zip(cats, ["0.75", "0.5", "0.25"], strict=True)):
        ax.barh([LABELS[k] for k in keys], shares[:, j], left=left, color=g, label=f"{cat}")
        left += shares[:, j]
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of bootstrap replicates (B = 500)")
    ax.legend(title="crossings of 0", frameon=False, ncol=3, fontsize=7, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    ax.grid(False)
    return save(fig, out, "crossings")


def fig_secondary(out: Path = OUT, i: int = 4) -> list[Path]:
    """Forest plot at C0 = 1,000 (index 4): Delta-hat / paid with the nominal pointwise 95%
    band of each h3 scenario (secondary_runs.md; nominal, no multiplicity correction)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 4.6), sharey=True)
    ys = np.arange(len(SCENARIOS))[::-1]
    for ax, (key, lab) in zip(axes, LABELS.items(), strict=True):
        ends = []
        for y, sid in zip(ys, SCENARIOS, strict=True):
            c = load(SEC / f"{sid}.yaml")["comparisons"][key]
            pay = c["delta"][i] / c["delta_over_paid"][i]  # C0 + H a of that scenario
            lo, d, hi = (100 * c[k][i] / pay for k in ("lower", "delta", "upper"))
            col = "k" if sid == "R0" else COLORS[key[:2]]
            ax.plot([lo, hi], [y, y], color=col, lw=1.2)
            ax.plot(d, y, "o", color=col, ms=3)
            ends += [] if sid == "h240" else [lo, hi]
        pad = 0.1 * (max(ends) - min(ends))
        ax.set_xlim(min(ends) - pad, max(ends) + pad)  # h240's band runs off both ends
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(lab)
        ax.set_xlabel("ΔCE / paid at C₀ = €1,000 (%)")
    axes[0].set_yticks(ys, [f"{x} (band clipped)" if x == "h240" else x for x in SCENARIOS])
    return save(fig, out, "secondary_forest")


def fig_shapley(out: Path = OUT, key: str = "P3-P1") -> list[Path]:
    """Shapley shares of a Delta over {fee, spread, tax} plus the frictionless gap v(empty), as
    a share of the amount paid, against C0 (diagnostics.md §5.2); they add up to the total."""
    r = load(SHAP)
    c0, c = np.array(r["c0"], dtype=float), r["comparisons"][key]
    sh = 100 / paid(c0)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    parts = {"none": ("frictionless gap (band: nominal 95%)", "0.4"),
             "fee": ("€1 order fee", "#c0392b"), "spread": ("spread", "#d4ac0d"),
             "tax": ("IRPF tax", "#2471a3")}  # fmt: skip
    for k, (lab, col) in parts.items():
        ax.plot(c0, np.array(c[k]["est"]) * sh, "o-", ms=3, color=col, label=lab)
    lo, hi = np.array(c["none"]["lower"]) * sh, np.array(c["none"]["upper"]) * sh
    ax.fill_between(c0, lo, hi, color="0.4", alpha=0.15, lw=0)
    ax.plot(c0, np.array(c["total"]) * sh, "k--", lw=1, label=f"total {key}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("initial capital C₀ (EUR)")
    ax.set_ylabel("share of ΔCE, % of amount paid")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return save(fig, out, f"shapley_{key.replace('-', '_')}")


def fig_tc(out: Path = OUT) -> list[Path]:
    """Median transfer coefficient against cap weights over R0's paths: P1-P3 and the target."""
    r = load(R0P)["by_policy"]
    c0 = np.array(load(R0P)["c0"], dtype=float)
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.plot(c0, r["P1"]["tc_cap_target"]["0.5"], "k:", label="target w*")
    for p in ("P1", "P2", "P3"):
        q = r[p]["tc_cap"]
        ax.plot(c0, q["0.5"], "o-", ms=3, color=COLORS[p], label=p)
        ax.fill_between(c0, q["0.1"], q["0.9"], color=COLORS[p], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("initial capital C₀ (EUR)")
    ax.set_ylabel("transfer coefficient (vs cap weights)")
    ax.legend(frameon=False)
    return save(fig, out, "transfer_coefficient")


def fig_ic(out: Path = OUT) -> list[Path]:
    """Monthly rank IC of M5 and M3 (inference.ic_series, as in Phase 3) with a 12-month mean;
    2000-01..2023-08 from Phase 3, then the holdout origins 2023-09..2026-08 (shaded)."""
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    parts = []
    for f in (FC3, FCH):
        d = pd.read_parquet(f)
        d["month"] = pd.PeriodIndex(d["month"], freq="M")
        parts.append(d.set_index(["month", "industry"]))
    for m, col in (("M5_lgbm", COLORS["P2"]), ("M3_ridge", COLORS["P1"])):
        ic = pd.concat([ic_series(d, m, TARGET) for d in parts]).sort_index()
        t = ic.index.to_timestamp()
        ax.plot(t, ic.to_numpy(), color=col, lw=0.4, alpha=0.4)
        ax.plot(t, ic.rolling(12).mean().to_numpy(), color=col, lw=1.4, label=f"{m}, 12-month mean")
    ax.axvspan(
        pd.Timestamp("2023-09-01"),
        pd.Timestamp("2026-08-31"),
        color="0.85",
        label="holdout",
        zorder=0,
    )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("rank IC (monthly)")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left")
    return save(fig, out, "ic_series")


def fig_paths(out: Path = OUT, c0: float = 1000.0) -> list[Path]:
    """After-tax TWR index on the realized E path and on the holdout, primary run, C0 = 1,000
    (realized.returns: the last month ends at W_T). One path each: descriptive."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.9), gridspec_kw={"width_ratios": [141, 60]})
    panels = [(axes[0], RET_E, "2012-01", "evaluation block E, 2012-01..2023-09"),
              (axes[1], RET_H, "2023-10", "holdout, 2023-10..2026-09")]  # fmt: skip
    for ax, f, start, title in panels:
        d = pd.read_parquet(f)
        d = d[(d["c0"] == c0) & (d.get("sid", "R0") == "R0")]
        for p in ("P0", "P1", "P2", "P3", "P4"):
            r = np.asarray(d.loc[d["policy"] == p, "r"].iloc[0], dtype=float)
            t = pd.period_range(start, periods=len(r), freq="M").to_timestamp()
            ls = ":" if p == "P4" else "-"
            ax.plot(t, np.cumprod(1 + r), ls, color=COLORS[p], lw=1.2, label=p)
        ax.set_title(title)
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if ax is axes[0] else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("growth of €1 (TWR, after tax)")
    axes[0].legend(frameon=False, ncol=5, fontsize=7, title="P4 exploratory (dotted)")
    return save(fig, out, "realized_paths")


FIGURES: dict[str, Callable[[Path], list[Path]]] = {
    "delta": fig_delta, "ce": fig_ce, "crossings": fig_crossings, "secondary": fig_secondary,
    "shapley": fig_shapley, "tc": fig_tc, "ic": fig_ic, "paths": fig_paths,
}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES))
    names = ap.parse_args().only or list(FIGURES)
    style()
    for n in names:
        for p in FIGURES[n](OUT):
            print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
