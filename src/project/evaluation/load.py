"""Build a BundleStore for block K or E from the committed inputs (docs/math/evaluation.md §2).

Inputs: experiments/phase5/targets.parquet (w* per origin), experiments/phase3/forecasts.parquet
(mu per origin, models M5 and M0) and data/processed/daily_eur.parquet read only through the
holdout guard. Sigma per origin is recomputed exactly as for the targets: Ledoit-Wolf on the 60
months ending at the origin, EUR from 2003-12 and USD before (policy_covariance, D-007).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from project.data.holdout import guard_daily, read_holdout
from project.evaluation.bundles import MARKET, BundleStore, block_months, make_store
from project.policies.target import aligned, policy_covariance
from project.risk.covariance import rolling_ledoit_wolf
from project.simulator.engine import Costs

SNAP = Path("config/data_snapshot.yaml")
MODELS = {"M5": "M5_lgbm", "M0": "M0_zero"}


def monthly(r: pd.DataFrame) -> pd.DataFrame:
    per = pd.DatetimeIndex(r.index).to_period("M")
    return (1 + r).groupby(per).prod(min_count=1) - 1


def load_store(block: str, root: Path = Path(".")) -> BundleStore:
    targets = pd.read_parquet(root / "experiments/phase5/targets.parquet")
    fc = pd.read_parquet(root / "experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    df = pd.read_parquet(root / "data/processed/daily_eur.parquet").set_index("date")
    df = guard_daily(df, read_holdout(root / SNAP)).reset_index()
    return build_store(block_months(block), targets, fc, df)


def build_store(
    months: pd.PeriodIndex, targets: pd.DataFrame, fc: pd.DataFrame, df: pd.DataFrame
) -> BundleStore:
    """The store of ``months`` from in-memory inputs (fc month as Period; df long daily rows
    date, asset, r_usd, r_eur already through the guard). load_store and the holdout run
    (h4h) share it, so both build Sigma, mu and w* the same way."""
    inds = sorted(targets["industry"].unique())
    wide_eur = df.pivot_table(index="date", columns="asset", values="r_eur")
    wide_usd = df.pivot_table(index="date", columns="asset", values="r_usd")
    last = fc["month"].max()
    cov_usd = rolling_ledoit_wolf(monthly(wide_usd[inds]).loc[:last], window=60)
    cov_eur = rolling_ledoit_wolf(monthly(wide_eur[inds]).loc[:last].dropna(how="all"), window=60)
    zero = pd.Series(0.0, index=inds)
    sigma = {}
    for m in months:
        _, assets, est = policy_covariance(m - 1, cov_usd, cov_eur)
        sigma[m - 1] = aligned(zero, assets, est.sigma)[1]
    mu = {
        name: fc.pivot(index="month", columns="industry", values=col)[inds]
        for name, col in MODELS.items()
    }
    daily = wide_eur[[*inds, MARKET]]
    if daily.loc[pd.DatetimeIndex(daily.index).to_period("M").isin(months)].isna().any().any():
        raise ValueError("missing daily EUR returns inside the block")
    return make_store(months, daily, targets, sigma, mu)


def ter_map(industries: list[str], root: Path = Path(".")) -> dict[str, float]:
    """TERs from config/frictions.yaml (broker.etf_ter): P0's market ETF and every industry ETF."""
    cfg = yaml.safe_load((root / "config/frictions.yaml").read_text(encoding="utf-8"))
    ter = cfg["broker"]["etf_ter"]
    p0, ind = float(ter["p0_market_etf"]["value"]), float(ter["industry_etf"]["value"])
    return {**dict.fromkeys(industries, ind), MARKET: p0}


def scenario_costs(
    scenario: str, plan_fee: str = "plan_fee_0", root: Path = Path(".")
) -> tuple[Costs, float]:
    """evaluation.md §6.2: (Costs for P1-P4 with s_IND, s_P0) for one spread scenario.

    F is broker.fee_regular_order and F_plan the named fee_plan_execution scenario (primary:
    plan_fee_0, D-001); both spreads are one-way fractions of the mid price (spreads.md)."""
    b = yaml.safe_load((root / "config/frictions.yaml").read_text(encoding="utf-8"))["broker"]
    scen = b["spread"]["scenarios"]
    if scenario not in scen:
        raise KeyError(f"unknown spread scenario {scenario!r}; have {sorted(scen)}")
    fp = float(b["fee_plan_execution"]["scenarios"][plan_fee]["value"])
    costs = Costs(float(b["fee_regular_order"]["value"]), fp, float(scen[scenario]["IND"]))
    return costs, float(scen[scenario]["P0"])
