"""Simulation checks V5, V6, V7 and V9 of deep_forecasting.md §6. No 1990s-or-later real return
is scored here except, permuted or month-shuffled, as noise.

  v5  strong planted signals: NN_star against ridge (interaction, then linear signal)
  v5t diagnosis of v5: linear signal, training length 150, 300 and 1200 months, then almost
      no noise; the error against the truth is split into shrinkage and noise
  v6  3-factor data with nonlinear loadings: factor space and forecast error as T grows
  v7  placebo: development block with labels permuted across industries within each month
  v9  realistic signal on the O design: real features, oracle mean IC near 0.05, noise = real
      demeaned cross-sections taken from randomly drawn other months (keeps cross-correlation)
Each replication is stored in data/interim/deep/sim/, so an interrupted check resumes.

Run:  python scripts/deep/sim_checks.py v5|v5t|v6|v7|v9 [--reps R] [--workers 10]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from project.data.panel import load_panel
from project.evaluation.forecast_tests import diebold_mariano, monthly_loss
from project.evaluation.inference import hac_mean_test, holm, ic_series
from project.models import adapters as A
from project.models import deep_data as D
from project.models import deep_nets as N
from project.models import deep_year as Y
from project.models.walkforward import make_split, rows

OUT, TMP = Path("experiments/deep"), Path("data/interim/deep/sim")
STAR = ["NN_star", "CA_star"]
Row = dict[str, Any]


def synthetic(rng: np.random.Generator, months: int, n: int = 49) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [pd.period_range("1970-01", periods=months, freq="M"), [f"I{k:02d}" for k in range(n)]],
        names=["month", "industry"],
    )
    df = pd.DataFrame({c: rng.uniform(-1, 1, len(idx)) for c in D.Z_COLS}, index=idx)
    df[D.D_COLS] = 0.0
    for c in D.X_COLS:
        df[c] = np.repeat(rng.normal(size=months), n)
    return df


def center(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="month").transform("mean")


def walk(df: pd.DataFrame, years: list[int], pool: ProcessPoolExecutor) -> pd.DataFrame:
    """NN_star, CA_star and demeaned ridge forecasts with the label."""
    parts = []
    for y in years:
        s = make_split(y)
        tr, va, te = (rows(df, b) for b in (s.train, s.val, s.test))
        fc, _ = Y.run_year(tr, va, te, map_fn=pool.map)
        parts.append(fc[STAR].assign(ridge=center(A.ridge(tr, va, te)[0])))
    out = pd.concat(parts)
    return out.assign(**{A.TARGET: df.loc[out.index, A.TARGET]}).dropna()


def mean_ic(fc: pd.DataFrame, m: str) -> pd.Series:
    flat = fc[m].groupby(level="month").std() < 1e-12
    with np.errstate(invalid="ignore"):
        return ic_series(fc, m, A.TARGET).where(~flat, 0.0)


def v5(rep: int, pool: ProcessPoolExecutor) -> list[Row]:
    out = []
    for kind in ("interaction", "linear"):
        rng = np.random.default_rng([5, rep, kind == "linear"])
        df = synthetic(rng, 420)
        g = np.sign(df["z_rev"]) * df["z_bm"] if kind == "interaction" else df["z_mom"]
        df[A.TARGET] = center(0.01 * g + rng.normal(0, 0.05, len(df)))
        s = make_split(2000)  # 299 training and 59 validation months; the last 60 are the test
        te = rows(df, (pd.Period("2000-01", "M"), pd.Period("2004-12", "M")))
        tr, va = rows(df, s.train), rows(df, s.val)
        fc, _ = Y.run_year(tr, va, te, map_fn=pool.map, ca_grid=[])
        r = center(A.ridge(tr, va, te)[0])
        y = te[A.TARGET]
        zero = monthly_loss(y, 0 * r).mean()
        gain = (monthly_loss(y, r).mean() - monthly_loss(y, fc["NN_star"]).mean()) / zero
        oracle = 1 - monthly_loss(y, center(0.01 * g).loc[te.index]).mean() / zero
        out.append({"case": kind, "r2_ridge": 1 - monthly_loss(y, r).mean() / zero,
                    "r2_gain_nn": gain, "r2_oracle": oracle})  # fmt: skip
    return out


def v5t(rep: int, pool: ProcessPoolExecutor) -> list[Row]:
    """If the linear-signal deficit of v5 is estimation cost, it shrinks as training grows."""
    out = []
    for t, sd in ((150, 0.05), (300, 0.05), (1200, 0.05), (300, 0.0005)):
        rng = np.random.default_rng([55, rep, t])
        df = synthetic(rng, t + 180)  # t training, 60 validation and 120 test months
        g = df["z_mom"]
        df[A.TARGET] = center(0.01 * g + rng.normal(0, sd, len(df)))
        tr, va, te = (df.iloc[a * 49 : e * 49] for a, e in
                      ((0, t), (t, t + 60), (t + 60, t + 180)))  # fmt: skip
        fc, _ = Y.run_year(tr, va, te, map_fn=pool.map, ca_grid=[])
        fc["ridge"], y = center(A.ridge(tr, va, te)[0]), te[A.TARGET]
        fc["oracle"] = center(0.01 * g).loc[te.index]
        zero = monthly_loss(y, 0 * fc["ridge"]).mean()
        r2 = {m: 1 - monthly_loss(y, fc[m]).mean() / zero for m in ("NN_star", "ridge", "oracle")}
        # f = slope * truth + rest: E(f - truth)^2 = (1 - slope)^2 E truth^2 + E rest^2
        o, part = fc["oracle"], {}
        for m, tag in (("NN_star", "nn"), ("ridge", "ridge")):
            b = float((fc[m] * o).sum() / (o**2).sum())
            part[f"slope_{tag}"] = b
            part[f"shrink_{tag}"] = (1 - b) ** 2 * float((o**2).mean()) / zero
            part[f"noise_{tag}"] = float(((fc[m] - b * o) ** 2).mean()) / zero
        out.append({"case": f"T={t}, sd={sd}", "r2_ridge": r2["ridge"], "r2_oracle": r2["oracle"],
                    "r2_gain_nn": r2["NN_star"] - r2["ridge"], **part})  # fmt: skip
    return out


def v6(rep: int, pool: ProcessPoolExecutor) -> list[Row]:
    out = []
    for kind, t in product(("identifiable", "blind"), (120, 360, 1080)):
        rng = np.random.default_rng([6, rep])
        df = synthetic(rng, t + 120)  # the last 120 months: half validation, half test
        z = {c: df[f"z_{c}"].to_numpy() for c in A.CHARS}
        if kind == "identifiable":  # every loading has a linear part in Z (Proposition 4)
            b = np.c_[np.sin(np.pi * z["mom"]), z["rev"] * (1 + z["bm"]), 2 * z["beta"] ** 3]
        else:  # loadings 2 and 3 are uncorrelated with every characteristic
            b = np.c_[np.sin(np.pi * z["mom"]), 2 * z["rev"] * z["bm"], 2 * np.abs(z["beta"]) - 1]
        lam, f = np.array([0.01, 0.01, -0.01]), rng.normal(0, 0.03, (t + 120, 3))
        f = f + lam
        mu = center(pd.Series(b @ lam, index=df.index))
        df[A.TARGET] = center(pd.Series((b * np.repeat(f, 49, axis=0)).sum(1), index=df.index)
                              + rng.normal(0, 0.04, len(df)))  # fmt: skip
        tr, va, te = (D.build(df.iloc[a * 49 : e * 49]) for a, e in
                      ((0, t), (t, t + 60), (t + 60, t + 120)))  # fmt: skip
        sc = D.Scale.of(tr)
        tt = [N.tensors(m, sc, True) for m in (tr, va, te)]
        fit = N.train("ca", (32, 16), 3, 1e-5, 1e-3, tt[0], tt[1], seed=0, max_epochs=400)
        fh = N.factors(fit.net, tt[2])
        true = f[t + 60 :]
        ang = subspace_angles(fh - fh.mean(0), true - true.mean(0)).max()
        # bound: the best linear map from managed portfolios to the TRUE factors, fitted on train
        x, g = D.managed_portfolios(tr), f[:t]
        c = np.linalg.lstsq(x - x.mean(0), g - g.mean(0), rcond=None)[0]
        xo = D.managed_portfolios(te) @ c
        bound = subspace_angles(xo - xo.mean(0), true - true.mean(0)).max()
        pred = sc.s * N.loadings(fit.net, tt[2]) @ N.factors(fit.net, tt[0]).mean(0)
        err = pred - mu.to_numpy()[(t + 60) * 49 :].reshape(60, 49)
        out.append({"case": f"{kind} T={t}", "max_angle_deg": np.degrees(ang),
                    "oracle_angle_deg": np.degrees(bound),
                    "forecast_rmse": np.sqrt(np.mean(err**2)),
                    "zero_rmse": float(mu.iloc[(t + 60) * 49 :].std())})  # fmt: skip
    return out


def v7(rep: int, pool: ProcessPoolExecutor) -> list[Row]:
    rng = np.random.default_rng([7, rep])
    df = load_panel().loc["1970-01":"1999-12"].copy()  # type: ignore[misc]
    df[A.TARGET] = df.groupby(level="month")[A.TARGET].transform(
        lambda s: rng.permutation(s.to_numpy())
    )
    fc = walk(df, list(range(1990, 2000)), pool)
    return [{"case": m, "mean_ic": mean_ic(fc, m).mean()} for m in [*STAR, "ridge"]]


def v9(rep: int, pool: ProcessPoolExecutor) -> list[Row]:
    rng = np.random.default_rng([9, rep])
    df = load_panel().loc["1970-01":"2023-08"].copy()  # type: ignore[misc]
    real = df[A.TARGET].unstack("industry")
    full = real.index[real.notna().all(axis=1)]
    draw = real.loc[full[rng.integers(0, len(full), len(real))]].set_axis(real.index)
    noise = draw.stack().reindex(df.index)
    g = center(df["z_mom"] + 2 * np.sign(df["z_rev"]) * df["z_bm"])
    g = g / g.groupby(level="month").transform("std")
    sd = noise.groupby(level="month").transform("std")
    mu = 0.04 * sd.mean() * g  # signal sd = 4% of noise sd
    df[A.TARGET] = center(mu + noise)
    fc = walk(df, list(range(2000, 2024)), pool).assign(oracle=mu)
    y, zero = fc[A.TARGET], monthly_loss(fc[A.TARGET], 0 * fc["ridge"]).mean()
    out = []
    for m in [*STAR, "ridge", "oracle"]:
        ic = mean_ic(fc, m).to_numpy()
        dm = diebold_mariano(y, fc["ridge"], fc[m]) if m != "ridge" else {"p_one_sided": np.nan}
        out.append({"case": m, "mean_ic": ic.mean(), "ic_se": hac_mean_test(ic)[1],
                    "p_t1": hac_mean_test(ic)[3] / 2 if ic.mean() > 0 else 1.0,
                    "r2_vs_zero": 1 - monthly_loss(y, fc[m]).mean() / zero,
                    "p_t2": dm["p_one_sided"]})  # fmt: skip
    for p in ("p_t1", "p_t2"):
        for r, h in zip(out[:2], holm([out[0][p], out[1][p]]), strict=True):
            r[f"{p}_holm"] = h
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["v5", "v5t", "v6", "v7", "v9"])
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fn = {"v5": v5, "v5t": v5t, "v6": v6, "v7": v7, "v9": v9}[a.check]
    with ProcessPoolExecutor(a.workers) as pool:
        for rep in range(a.reps):
            f = TMP / f"{a.check}_{rep}.csv"
            if not f.exists():
                pd.DataFrame(fn(rep, pool)).assign(rep=rep).to_csv(f, index=False)
                print(f"{a.check} rep {rep} done", flush=True)
    d = pd.concat([pd.read_csv(TMP / f"{a.check}_{r}.csv") for r in range(a.reps)])
    d.to_csv(OUT / f"sim_{a.check}.csv", index=False)
    g = d.drop(columns="rep").groupby("case", sort=False)
    print(pd.concat({"mean": g.mean(), "mc_se": g.std() / np.sqrt(a.reps)}, axis=1).T.to_string())


if __name__ == "__main__":
    main()
