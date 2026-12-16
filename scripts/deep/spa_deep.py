"""Search adjustment of deep_forecasting.md §5: Reality Check, SPA and stepM with the deep models.

Same procedure, calibration and seed as scripts/snooping/spa_o.py (data_snooping.md §1, §9 option
1); only the candidate sets grow by NN1-NN5, NN_star, CA_star and CA_macro:
  IC version    21 earlier candidates + 8 = 29
  loss version  M1-M5 + 8 = 13 (M1-M5 exactly as in spa_o.py; deep forecasts sum to 0 by month)
Written before the run on O finished. Output: experiments/deep/spa_deep.yaml.

Run:  python scripts/deep/spa_deep.py [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "snooping"))
import spa_o as S

from project.evaluation.inference import flat_months, ic_series

DEEP = ["NN1", "NN2", "NN3", "NN4", "NN5", "NN_star", "CA_star", "CA_macro"]
OUT = Path("experiments/deep/spa_deep.yaml")


def add_deep(base: pd.DataFrame, loss: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = pd.read_parquet("experiments/deep/forecasts_O.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    fc = fc.set_index(["month", "industry"])
    y, base, loss = fc[S.TARGET], base.copy(), loss.copy()
    zero = (y**2).groupby(level="month").mean()
    for m in DEEP:  # a constant forecast ranks nothing: IC 0 (data_snooping.md §9)
        flat = flat_months(fc[m])
        with np.errstate(invalid="ignore"):
            base[m] = ic_series(fc, m, S.TARGET).where(~flat, 0.0)
        loss[m] = zero - ((y - fc[m]) ** 2).groupby(level="month").mean()
    if base.isna().any().any() or loss.isna().any().any():
        raise SystemExit("the deep forecasts do not cover the common months")
    return base, loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="20 reps, B 199; nothing kept or shown")
    a = ap.parse_args()
    if a.smoke:
        S.REPS, S.B = 20, 199
    elif S._git("status", "--porcelain", "--", ".", ":(exclude)experiments"):
        raise SystemExit("a logged run needs a clean tree")
    code = Path(__file__).read_bytes() + Path(S.__file__).read_bytes()
    prov = {"git_hash": S._git("rev-parse", "HEAD"),
            "config_hash": hashlib.sha256(code).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(S.SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    rng_size, rng_real = (np.random.default_rng(s) for s in np.random.SeedSequence(S.ROOT).spawn(2))
    base, loss = add_deep(*S.series())
    names = [*S.FEATURES, *(f"-{f}" for f in S.FEATURES), *S.MODELS, *DEEP]
    cal = {"ic29": S.size(base.to_numpy(), True, rng_size),
           "mse13": S.size(loss.to_numpy(), False, rng_size)}  # fmt: skip
    if a.smoke:
        print("smoke ok:", base.shape, loss.shape, len(names))
        return
    k = {"ic29": str(len(names)), "mse13": str(loss.shape[1])}
    S.log([(v, f"size {q}|alpha*", f"{c[q]['size']:.4g}|{c[q]['alpha_star']:.4g}", k[v])
           for v, c in cal.items() for q in ("rc", "spa_c")], prov)  # fmt: skip
    res = {"ic29": S.real(S.ic_panel(base.to_numpy()), names, cal["ic29"], rng_real),
           "mse13": S.real(loss.to_numpy(), [*loss], cal["mse13"], rng_real)}  # fmt: skip
    S.log([(v, "p_rc|p_spa_c|stepM", f"{r['p_rc']:.4g}|{r['p_spa_c']:.4g}|{';'.join(r['stepm'])}",
            k[v]) for v, r in res.items()], prov)  # fmt: skip
    doc = {"provenance": prov, "spec": "docs/math/deep_forecasting.md §5", "size": cal,
           "months": [str(base.index[0]), str(base.index[-1])], "results": res}  # fmt: skip
    OUT.write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8", newline="\n")
    print(yaml.safe_dump(res, sort_keys=False))


if __name__ == "__main__":
    main()
