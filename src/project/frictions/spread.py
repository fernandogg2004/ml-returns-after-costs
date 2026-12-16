"""Half-spread calibration from Xetra Liquidity Measures (docs/math/spreads.md §4).

Inputs are round-trip XLM values in bp (EUR 100,000), months x ISINs. Outputs are one-way
half-spreads as **fractions** (s = bp / 1e4 / 2), the unit of `Costs.half_spread`: a buy pays
P(1 + s). By Proposition 1 (spreads.md §3) each value is an upper bound on the small-order
quoted half-spread on Xetra; M1 (venue) and M2 (timing) are handled by scenarios S2 and S3.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

BP = 1e-4  # one basis point as a fraction


@dataclass(frozen=True)
class GroupEstimate:
    s: float  # one-way half-spread (fraction): primary estimator of spreads.md §4
    iqr_months: tuple[float, float]  # quartiles over months (P0: x_jm; IND: monthly median)
    iqr_etfs: tuple[float, float] | None  # quartiles over per-ETF medians (IND only)
    n_months: dict[str, int]  # usable months per ISIN


def one_way(xlm_bp: pd.DataFrame) -> pd.DataFrame:
    """x_jm = XLM_jm / 2, converted from bp to a fraction; negative values are rejected."""
    if (xlm_bp < 0).to_numpy().any():  # impossible under Proposition 1: a data error
        raise ValueError("negative XLM value")
    return xlm_bp * (BP / 2)


def group_estimate(x: pd.DataFrame, isins: list[str], min_months: int = 24) -> GroupEstimate:
    """Median over months per ETF, then median over the group's ETFs (spreads.md §4).

    x: one-way half-spreads (fractions), index months, columns ISINs; NaN = month unusable.
    Raises if any ETF has fewer than ``min_months`` usable months (coverage gate, §5.4).
    """
    sub = x.reindex(columns=isins)
    n = {i: int(sub[i].notna().sum()) for i in isins}
    short = {i: k for i, k in n.items() if k < min_months}
    if short:
        raise ValueError(f"coverage gate failed (< {min_months} months): {short}")
    per_etf = sub.median(skipna=True)
    s = float(per_etf.median())
    by_month = sub.iloc[:, 0] if len(isins) == 1 else sub.median(axis=1, skipna=True)
    return GroupEstimate(
        s=s,
        iqr_months=_quartiles(by_month.dropna()),
        iqr_etfs=_quartiles(per_etf) if len(isins) > 1 else None,
        n_months=n,
    )


def _quartiles(v: pd.Series) -> tuple[float, float]:
    """First and third quartiles (pandas default: linear interpolation)."""
    return float(v.quantile(0.25)), float(v.quantile(0.75))


def scenarios(
    p0: GroupEstimate, ind: GroupEstimate, p0_close: GroupEstimate, ind_close: GroupEstimate
) -> dict[str, dict[str, float]]:
    """S0-S3 of spreads.md §4: {scenario: {'P0': s, 'IND': s}} (fractions, one-way)."""
    return {
        "S0": {"P0": 0.0, "IND": 0.0},
        "S1": {"P0": p0.s, "IND": ind.s},
        "S2": {"P0": 2 * p0.s, "IND": 2 * ind.s},
        "S3": {"P0": p0_close.s, "IND": ind_close.s},
    }
