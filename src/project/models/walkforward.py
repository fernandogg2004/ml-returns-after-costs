"""Walk-forward splits and driver (return_forecasting.md §4, as amended).

For test year y (feature months; label month = feature month + 1):
  train       1970-01 .. (y-6)-11
  purge       (y-6)-12
  validation  (y-5)-01 .. (y-1)-11     (59 months)
  purge       (y-1)-12
  test        y-01 .. y-12             (truncated to available, holdout-guarded months)
Timing rule enforced by ``check_split``: the last label of each fitting block is dated before
the first feature month of the block it serves (model for year y uses data known by Dec y-1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

Block = tuple[pd.Period, pd.Period]  # inclusive feature-month bounds
FitPredict = Callable[
    [pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[pd.Series, dict[str, object]]
]


@dataclass(frozen=True)
class Split:
    year: int
    train: Block
    val: Block
    test: Block


FIRST_MONTH = pd.Period("1970-01", "M")


def _month(year: int, month: int) -> pd.Period:
    return pd.Period(f"{year}-{month:02d}", "M")


def make_split(year: int, first: pd.Period = FIRST_MONTH) -> Split:
    return Split(
        year,
        (first, _month(year - 6, 11)),
        (_month(year - 5, 1), _month(year - 1, 11)),
        (_month(year, 1), _month(year, 12)),
    )


def check_split(s: Split) -> None:
    """Raise unless blocks are ordered and each fitting label precedes the block it serves."""
    if not (s.train[0] <= s.train[1] < s.val[0] <= s.val[1] < s.test[0] <= s.test[1]):
        raise ValueError(f"blocks out of order: {s}")
    if not s.train[1] + 1 < s.val[0]:  # last training label month < first validation month
        raise ValueError(f"training labels reach the validation block: {s}")
    if not s.val[1] + 1 < s.test[0]:  # last validation label month < first test month
        raise ValueError(f"validation labels reach the test block: {s}")


def rows(panel: pd.DataFrame, block: Block) -> pd.DataFrame:
    months = pd.PeriodIndex(panel.index.get_level_values("month"))
    return panel.loc[(months >= block[0]) & (months <= block[1])]


def walk_forward(
    panel: pd.DataFrame, years: list[int], fit_predict: FitPredict
) -> tuple[pd.Series, dict[int, dict[str, object]]]:
    """Run ``fit_predict(train, val, test)`` per test year; concatenate test predictions."""
    preds: list[pd.Series] = []
    info: dict[int, dict[str, object]] = {}
    for y in years:
        s = make_split(y)
        check_split(s)
        test = rows(panel, s.test)
        if test.empty:
            continue
        p, meta = fit_predict(rows(panel, s.train), rows(panel, s.val), test)
        if not p.index.equals(test.index):
            raise ValueError(f"predictions for {y} must be indexed exactly like the test rows")
        preds.append(p)
        info[y] = {**meta, "split": s}
    return pd.concat(preds).rename("forecast"), info
