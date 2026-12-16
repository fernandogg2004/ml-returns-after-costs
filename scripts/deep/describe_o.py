"""Descriptive figures quoted in docs/results/deep_forecasting.md §4 (not tests).

Reads experiments/deep/forecasts_O.parquet and run_O.json; writes experiments/deep/note_O.yaml.
Run:  python scripts/deep/describe_o.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from project.evaluation.inference import flat_months

DIR, TARGET = Path("experiments/deep"), "r_next_dm"
STAR = ["NN_star", "CA_star"]
SHOW = [*STAR, "M2_ols3", "M3_ridge", "M5_lgbm"]


def main() -> None:
    fc = pd.read_parquet(DIR / "forecasts_O.parquet").set_index(["month", "industry"])
    sel = json.loads((DIR / "run_O.json").read_text("utf-8"))["selection"]
    loss = fc[[*SHOW, "M0_zero"]].rsub(fc[TARGET], axis=0).pow(2).groupby(level="month").mean()
    zero = loss["M0_zero"].mean()
    by_month = fc[SHOW].groupby(level="month")
    out: dict[str, Any] = {
        "dispersion_bp": (1e4 * by_month.std().mean()).round(1).to_dict(),
        "rank_correlation": by_month.rank().corr().round(2).to_dict(),
    }
    for m in STAR:
        d = loss["M3_ridge"] - loss[m]
        top = d.abs().nlargest(3).index
        recs = [r[m] for r in sel.values()]
        out[m] = {
            "gain_over_ridge_points": float(100 * d.mean() / zero),
            "share_of_months_better": float((d > 0).mean()),
            "gain_without_top3_points": float(100 * d.drop(top).mean() / zero),
            "top3_months": list(top),
            "seed_sd_bp": float(1e4 * np.mean([r["seed_sd"] for r in recs])),
            "years_validation_not_below_zero_forecast": [
                y for y, r in sel.items() if r[m]["val"] >= r["zero_val"]
            ],
            "chosen": {f: dict(Counter(str(r[f]) for r in recs)) for f in ("depth", "k", "kappa")},
        }
    enet = fc["M4_enet"]  # D-014: stability over pairs of consecutive non-constant months only
    flat = flat_months(enet)
    wide = enet.unstack("industry").rank(axis=1)
    pairs = [k for k in range(1, len(wide)) if not (flat.iloc[k] or flat.iloc[k - 1])]
    out["M4_enet"] = {
        "constant_months": int(flat.sum()),
        "stability_non_constant": float(
            np.mean([wide.iloc[k].corr(wide.iloc[k - 1]) for k in pairs])
        ),
        "pairs": len(pairs),
    }
    text = yaml.safe_dump(out, sort_keys=False)
    (DIR / "note_O.yaml").write_text(text, "utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
