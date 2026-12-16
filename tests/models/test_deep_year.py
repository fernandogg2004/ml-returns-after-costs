"""Selection and leakage of the yearly driver (deep_forecasting.md §4, V2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from project.models import deep_year as Y
from project.models.adapters import TARGET
from project.models.walkforward import check_split, make_split, rows
from tests.models.test_deep_nets import panel

NN = [Y.Config("nn", d, 0, 1e-5, 1e-2) for d in (1, 2)]
CA = [Y.Config("ca", d, k, 1e-5, 1e-2) for d, k in ((0, 1), (1, 3))]


def blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = make_split(1982)
    check_split(s)
    return rows(df, s.train), rows(df, s.val), rows(df, s.test)


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    return Y.run_year(*blocks(df), nn_grid=NN, ca_grid=CA, seeds=(0, 1), max_epochs=4)


def test_grid_sizes_match_the_spec() -> None:
    assert (len(Y.NN_GRID), len(Y.CA_GRID), len(Y.SEEDS)) == (40, 48, 5)


def test_forecasts_ignore_everything_after_the_decision() -> None:
    """Changing test-year labels, and all features after June, must not move any forecast
    dated up to June; the reconstruction, which uses month t + 1 returns, must move."""
    df = panel(156, 10, seed=2)  # 1970-01 .. 1982-12
    a, _ = run(df)
    bad = df.copy()
    m = pd.PeriodIndex(bad.index.get_level_values("month"))
    rng = np.random.default_rng(0)
    known = m < pd.Period("1981-12", "M")  # labels known by December 1981
    bad.loc[~known, TARGET] = rng.normal(0, 1, int((~known).sum()))
    late = m > pd.Period("1982-06", "M")
    cols = [c for c in bad.columns if c != TARGET]
    bad.loc[late, cols] = rng.normal(0, 1, (int(late.sum()), len(cols)))
    b, _ = run(bad)
    early = a.index.get_level_values("month") <= pd.Period("1982-06", "M")
    fc = [c for c in a.columns if c != "CA_recon"]
    pd.testing.assert_frame_equal(a.loc[early, fc], b.loc[early, fc], check_exact=True)
    assert not np.allclose(a.loc[early, "CA_recon"], b.loc[early, "CA_recon"])


def test_star_is_the_lowest_validation_loss_and_unlabelled_rows_get_forecasts() -> None:
    df = panel(156, 10, seed=3)
    last = df.index.get_level_values("month") == pd.Period("1982-12", "M")
    df.loc[last, TARGET] = np.nan
    fc, rec = run(df)
    nn = {k: rec[k]["val"] for k in ("NN1", "NN2", "NN_star")}  # type: ignore[index]
    assert nn["NN_star"] == min(nn["NN1"], nn["NN2"])
    assert fc.drop(columns="CA_recon").notna().all().all() and len(fc) == 120
    np.testing.assert_allclose(
        fc.drop(columns="CA_recon").groupby(level="month").sum(), 0.0, atol=1e-6
    )
