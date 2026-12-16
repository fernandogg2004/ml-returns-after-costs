"""Dashboard data: committed results reshaped into tidy tables.

Every function reads a committed file under experiments/ and returns a long DataFrame. Nothing
is estimated here: the only arithmetic is the rescaling to a share of the money paid in,
C0 + H a, which the result notes also report. No network, no simulation, no refit.
"""

from __future__ import annotations

import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
EXP = ROOT / "experiments"
CONF = EXP / "phase6/confirmatory.yaml"
P4E = EXP / "phase6/p4_e.yaml"
SEC = EXP / "phase6/secondary"
SHAP = EXP / "phase6/shapley/shapley.yaml"
R0P = EXP / "phase6/realized/r0_paths.yaml"
HOLD = EXP / "phase6/holdout/holdout.yaml"
H1 = EXP / "phase2/h1_ic.csv"
H1M = EXP / "phase3/h1_model.csv"
R2 = EXP / "phase3/r2_oos.csv"
CHARS = {"mom": "Momentum 12–1", "rev": "Reversal 1m", "vol1": "Volatility 1m",
         "vol12": "Volatility 12m", "beta": "Market beta", "bm": "Book-to-market",
         "size": "Average firm size", "nfirms": "Number of firms"}  # fmt: skip
H, A = 120, 100.0  # primary horizon (months) and contribution (EUR), evaluation.md §1
# plain names for the everyone's view
NAMES = {"P0": "Simple savings plan", "P1": "Monthly trader", "P2": "New-money steerer",
         "P3": "Patient adjuster", "P4": "Advanced method"}  # fmt: skip
COMPARISONS = {"P2-P0": "P2 − P0", "P3-P0": "P3 − P0", "P3-P1": "P3 − P1"}
# h3 scenarios in the order of the secondary note (scripts/reporting/figures.py SCENARIOS)
SCENARIOS = ["R0", "g2", "g10", "a50", "a250", "h24", "h60", "h240", "f0", "f2", "fplan1",
             "day16", "s0", "s2", "s3", "taxoff", "o1b", "o2b", "o3b", "tmoff", "voi",
             "kelly"]  # fmt: skip


@cache
def load(path: Path) -> dict[str, Any]:
    """Parsed YAML, read once per process (the files are committed and do not change)."""
    out: dict[str, Any] = yaml.safe_load(path.read_text("utf-8"))
    return out


def paid(c0: float | pd.Series, h: int = H, a: float = A) -> Any:
    """Money paid in over the horizon, C0 + H a: the denominator of every share."""
    return c0 + h * a


@cache
def commit(path: Path) -> str:
    """Short git hash of the run behind a result file: from its provenance block (YAML), or
    else the last commit that touched the file (CSV outputs carry no provenance block)."""
    if path.suffix == ".yaml":
        d = load(path)
        g = (d.get("provenance") or {}).get("git_hash") or d.get("git_hash") or ""
        return str(g)[:7]
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(path)], cwd=ROOT,
                         capture_output=True, text=True, check=False)  # fmt: skip
    return out.stdout.strip()[:7]


def grid() -> list[float]:
    """The pre-registered capital grid C (evaluation.md §1)."""
    return [float(c) for c in load(CONF)["c0"]]


def bands() -> pd.DataFrame:
    """Confirmatory Delta-hat with simultaneous sup-t bands (H4: P2-P0, P3-P0; H5: P3-P1)."""
    r = load(CONF)
    rows = []
    for key, c in r["comparisons"].items():
        for i, c0 in enumerate(r["c0"]):
            rows.append({"comparison": key, "label": COMPARISONS[key],
                         "hypothesis": c["hypothesis"], "level": 1 - c["alpha"], "c0": c0,
                         "delta": c["delta"][i], "lower": c["lower"][i], "upper": c["upper"][i],
                         "sigma": c["sigma"][i], "mc_se": c["mc_se"][i],
                         "excludes_zero": c["lower"][i] > 0 or c["upper"][i] < 0,
                         # 'excluded' is evaluation.md §5's degenerate case (sigma = 0, dropped
                         # from the sup-t max), not "the band excludes 0"
                         "dropped_from_max": bool(c["excluded"][i])})  # fmt: skip
    return _shares(pd.DataFrame(rows), ["delta", "lower", "upper"])


def ce() -> pd.DataFrame:
    """CE of P0-P3 (gamma = 5) on the confirmatory run, with its Monte Carlo s.e."""
    r = load(CONF)
    rows = [{"policy": p, "c0": c0, "ce": r["ce"][j][i], "ce_se": r["ce_se"][j][i]}
            for j, p in enumerate(r["policies"]) for i, c0 in enumerate(r["c0"])]  # fmt: skip
    return _shares(pd.DataFrame(rows), ["ce"])


def p4() -> pd.DataFrame:
    """P4 (exploratory, D-008): Delta-hat with nominal +/- 1.96 sigma bands, B = 20."""
    r = load(P4E)
    rows = [{"comparison": k, "c0": c0, "delta": c["delta"][i], "lower": c["lower"][i],
             "upper": c["upper"][i]}
            for k, c in r["comparisons"].items() for i, c0 in enumerate(r["c0"])]  # fmt: skip
    return _shares(pd.DataFrame(rows), ["delta", "lower", "upper"])


def transfer() -> pd.DataFrame:
    """Transfer coefficient vs cap weights: 10/50/90% quantiles over R0's 200 paths."""
    r = load(R0P)
    rows = []
    for p in ("P1", "P2", "P3"):
        for name, src in ((p, "tc_cap"), ("target w*", "tc_cap_target")):
            if name == "target w*" and p != "P1":
                continue  # the target is the same for every policy; take it once
            q = r["by_policy"][p][src]
            rows += [{"policy": name, "c0": c0, "q10": q["0.1"][i], "median": q["0.5"][i],
                      "q90": q["0.9"][i]} for i, c0 in enumerate(r["c0"])]  # fmt: skip
    return pd.DataFrame(rows)


def shapley(key: str = "P3-P1") -> pd.DataFrame:
    """Shapley shares of one CE gap: frictionless gap ('none'), fee, spread, tax, and total."""
    r = load(SHAP)
    c = r["comparisons"][key]
    names = {"none": "frictionless gap", "fee": "€1 order fee", "spread": "spread",
             "tax": "IRPF tax"}  # fmt: skip
    rows = [{"part": names[k], "c0": c0, "delta": c[k]["est"][i], "lower": c[k]["lower"][i],
             "upper": c[k]["upper"][i]}
            for k in names for i, c0 in enumerate(r["c0"])]  # fmt: skip
    rows += [{"part": "total", "c0": c0, "delta": c["total"][i], "lower": None, "upper": None}
             for i, c0 in enumerate(r["c0"])]  # fmt: skip
    return _shares(pd.DataFrame(rows), ["delta", "lower", "upper"])


def scenarios(c0: float) -> pd.DataFrame:
    """Each h3 scenario's Delta-hat and nominal pointwise band at one C0, as a share of paid.

    A scenario's own amount paid (a50, a250 and the horizons differ) is recovered as
    delta / delta_over_paid, as in figures.fig_secondary."""
    i = grid().index(c0)
    rows = []
    for sid in SCENARIOS:
        for key, c in load(SEC / f"{sid}.yaml")["comparisons"].items():
            pay = c["delta"][i] / c["delta_over_paid"][i]
            rows.append({"scenario": sid, "comparison": key, "label": COMPARISONS[key],
                         **{f"{k}_pct": 100 * c[k][i] / pay for k in ("delta", "lower", "upper")},
                         "excludes_zero": c["lower"][i] > 0 or c["upper"][i] < 0})  # fmt: skip
    return pd.DataFrame(rows)


def voi() -> pd.DataFrame:
    """Value of information CE(P_j, M5) - CE(P_j, M0), nominal pointwise bands (secondary)."""
    r = load(SEC / "contrasts.yaml")
    rows = [{"policy": p, "c0": c0, "delta": c["delta"][i], "lower": c["lower"][i],
             "upper": c["upper"][i]}
            for p, c in r["contrasts"]["VOI"]["by_policy"].items()
            for i, c0 in enumerate(r["c0"])]  # fmt: skip
    return _shares(pd.DataFrame(rows), ["delta", "lower", "upper"])


def holdout() -> pd.DataFrame:
    """After-tax liquidated wealth on the one holdout path (2023-10..2026-09; descriptive)."""
    lc = load(HOLD)["layer_c"]
    return pd.DataFrame([{"policy": p, "c0": c0, "paid": m["paid"], "wealth": m["wealth"]}
                         for p, d in lc.items()
                         for c0, m in zip(d["c0"], d["metrics"], strict=True)])  # fmt: skip


def h1() -> pd.DataFrame:
    """H1 (Phase 2): mean rank IC per characteristic, two-sided, Holm over 8 (D-004)."""
    d = pd.read_csv(H1, index_col=0)
    return pd.DataFrame({"characteristic": [CHARS[str(k)] for k in d.index],
                         "mean IC": d.mean_ic.to_numpy(), "t": d.t.to_numpy(),
                         "p": d.p.to_numpy(), "Holm p": d.p_holm.to_numpy()})  # fmt: skip


def layer_a() -> pd.DataFrame:
    """H1-model on 2000-2023 (one-sided, Holm over 2) beside the holdout's IC (descriptive)."""
    m, r2, ha = pd.read_csv(H1M, index_col=0), pd.read_csv(R2, index_col=0), load(HOLD)["layer_a"]
    rows = []
    for key, lab in (("M3_ridge", "M3 ridge"), ("M5_lgbm", "M5 LightGBM")):
        rows.append({"model": lab, "mean IC 2000–2023": m.loc[key, "mean_ic"],
                     "t": m.loc[key, "t"], "Holm p": m.loc[key, "p_holm"],
                     "R² vs zero (%)": 100 * r2.loc[key, "r2_vs_M0"],
                     "mean IC holdout": ha[key]["mean_ic"], "t holdout": ha[key]["t"]})  # fmt: skip
    return pd.DataFrame(rows)


def _shares(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Add <col>_pct = 100 col / (C0 + H a) for each column (missing values stay missing)."""
    for c in cols:
        d[f"{c}_pct"] = 100 * pd.to_numeric(d[c]) / paid(d["c0"])
    return d
