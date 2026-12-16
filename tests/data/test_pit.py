"""The no-future-data test (data_layer.md §7.1): features at t are F_t-measurable.

Synthetic test: always runs. Real-data test: runs when the local snapshot exists (it is
git-ignored, so CI skips it) and checks months across the whole sample.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from project.data.panel import Inputs, build, load_inputs
from project.data.pit import feature_rows, truncate
from tests.data.test_panel import synthetic

RAW = Path("data/raw")


def assert_point_in_time(inp: Inputs, months: list[str]) -> None:
    full, _ = build(inp)
    for m in months:
        t = pd.Period(m, "M")
        cut, _ = build(truncate(inp, t))
        pd.testing.assert_frame_equal(
            feature_rows(cut, t), feature_rows(full, t), check_exact=False, rtol=1e-12, atol=1e-14
        )


def test_truncation_drops_future_and_respects_july_rule() -> None:
    inp = synthetic()
    cut = truncate(inp, pd.Period("1999-06", "M"))
    assert pd.PeriodIndex(cut.r_m.index)[-1] == pd.Period("1999-06", "M")
    assert pd.DatetimeIndex(cut.r_d.index)[-1] <= pd.Timestamp("1999-06-30 23:59:59")
    assert pd.DatetimeIndex(cut.x.index)[-1] <= pd.Timestamp("1999-06-30 23:59:59")
    # June 1999 may use formation years up to 1998 only; 1999's BE/ME arrives in July.
    assert [str(y) for y in cut.be_me.index] == ["1997", "1998"]
    july = truncate(inp, pd.Period("1999-07", "M"))
    assert [str(y) for y in july.be_me.index][-1] == "1999"


def test_synthetic_panel_is_point_in_time() -> None:
    # Includes the June/July BE/ME switch and the first EUR month.
    assert_point_in_time(synthetic(), ["1998-12", "1999-01", "1999-06", "1999-07", "2000-11"])


@pytest.mark.skipif(not (RAW / "MANIFEST.yaml").exists(), reason="local snapshot not present")
def test_real_panel_is_point_in_time() -> None:
    months = ["1970-06", "1985-07", "1999-01", "1999-02", "2008-09", "2015-06", "2023-08"]
    assert_point_in_time(load_inputs(RAW), months)
