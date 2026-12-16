"""Cross-sectional rank normalization (docs/math/data_layer.md §5).

  z_{k,i,t} = 2 (rank_t(x_{k,i,t}) - 1) / (N^k_t - 1) - 1  ∈ [-1, 1]

ranks are taken within month t over the decision universe U_t (industries observable at t),
with average ranks for ties; N^k_t counts non-missing values of feature k in U_t. Uses only
month-t data. Properties (tested): mean of z over non-missing values is exactly 0 (average
ranks preserve the rank sum), and z is invariant to strictly increasing transformations.
"""

from __future__ import annotations

import pandas as pd


def rank_normalize(x: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Row-wise rank to [-1, 1] among cells where ``universe`` is True; NaN elsewhere.

    A month with a single non-missing value maps it to 0 (the midpoint).
    """
    if not (x.index.equals(universe.index) and x.columns.equals(universe.columns)):
        raise ValueError("feature and universe frames must have identical labels")
    inside = x.where(universe.astype(bool))
    ranks = inside.rank(axis=1, method="average")
    n = inside.notna().sum(axis=1)
    z = (2.0 * (ranks - 1.0)).div(n - 1, axis=0) - 1.0
    return z.where(n.gt(1), 0.0, axis=0).where(inside.notna())


def impute_with_indicator(
    z: pd.DataFrame, universe: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Missing z inside U_t → 0 (median rank) plus an indicator; cells outside U_t stay NaN.

    Modeling assumption (spec §5): the imputation is uninformative about the label.
    """
    in_u = universe.astype(bool)
    missing = z.isna() & in_u
    return z.mask(missing, 0.0), missing.astype(float).where(in_u)
