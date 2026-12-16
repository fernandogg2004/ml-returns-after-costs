"""Tests for the walk-forward splits and driver (return_forecasting.md §4, amended)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project.models.walkforward import Split, check_split, make_split, rows, walk_forward


def P(s: str) -> pd.Period:
    return pd.Period(s, "M")


def test_split_boundaries_for_2000() -> None:
    s = make_split(2000)
    assert s.train == (P("1970-01"), P("1994-11"))
    assert s.val == (P("1995-01"), P("1999-11"))
    assert s.test == (P("2000-01"), P("2000-12"))
    n_val = (s.val[1] - s.val[0]).n + 1
    assert n_val == 59  # pre-registered 60-month block minus the purged month


@pytest.mark.parametrize("year", range(2000, 2024))
def test_every_registered_split_passes_timing_rule(year: int) -> None:
    check_split(make_split(year))


def test_check_split_rejects_label_overlap() -> None:
    bad = Split(
        2000,
        (P("1970-01"), P("1994-12")),
        (P("1995-01"), P("1999-11")),
        (P("2000-01"), P("2000-12")),
    )
    with pytest.raises(ValueError, match="training labels"):
        check_split(bad)
    bad2 = Split(
        2000,
        (P("1970-01"), P("1994-11")),
        (P("1995-01"), P("1999-12")),
        (P("2000-01"), P("2000-12")),
    )
    with pytest.raises(ValueError, match="validation labels"):
        check_split(bad2)


def panel() -> pd.DataFrame:
    months = pd.period_range("1970-01", "2003-08", freq="M")
    idx = pd.MultiIndex.from_product([months, ["A", "B"]], names=["month", "industry"])
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=len(idx)), "y": rng.normal(size=len(idx))}, index=idx)


def test_driver_never_shows_test_rows_to_the_model() -> None:
    seen: list[tuple[int, pd.Period, pd.Period]] = []

    def fit_predict(
        tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame
    ) -> tuple[pd.Series, dict[str, object]]:
        fit_months = pd.PeriodIndex(pd.concat([tr, va]).index.get_level_values("month"))
        test_months = pd.PeriodIndex(te.index.get_level_values("month"))
        seen.append((test_months.min().year, fit_months.max() + 1, test_months.min()))
        return pd.Series(tr["y"].mean(), index=te.index), {"n_train": len(tr)}

    preds, info = walk_forward(panel(), [2000, 2001, 2002, 2003], fit_predict)
    for _year, last_fit_label, first_test in seen:
        assert last_fit_label < first_test  # labels used for fitting precede the test block
    assert set(info) == {2000, 2001, 2002, 2003}
    last = pd.PeriodIndex(preds.index.get_level_values("month")).max()
    assert last == P("2003-08")  # test block truncated to available months


def test_driver_requires_aligned_predictions() -> None:
    def misaligned(
        tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame
    ) -> tuple[pd.Series, dict[str, object]]:
        return pd.Series(0.0, index=te.index[:-1]), {}

    with pytest.raises(ValueError, match="indexed exactly"):
        walk_forward(panel(), [2000], misaligned)
    assert len(rows(panel(), (P("2000-01"), P("2000-03")))) == 6
