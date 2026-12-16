"""Tests for project.data.panel.build on a small synthetic market spanning the 1999 EUR start."""

from __future__ import annotations

import numpy as np
import pandas as pd

from project.data.panel import Inputs, build

COLS = ["A", "B", "C"]


def synthetic() -> Inputs:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("1998-01-01", "2000-12-31")
    r_d = pd.DataFrame(rng.normal(0, 0.01, (len(days), 3)), index=days, columns=COLS)
    months = days.to_period("M")
    r_m = (1 + r_d).groupby(months).prod() - 1
    mkt_d = r_d.mean(axis=1)
    mkt_m = (1 + mkt_d).groupby(months).prod() - 1
    years = pd.PeriodIndex(["1997", "1998", "1999", "2000"], freq="Y")
    be_me = pd.DataFrame([[0.5, -0.1, 0.9]] * 4, index=years, columns=COLS)
    level = pd.DataFrame(10.0, index=r_m.index, columns=COLS)
    fx_days = days[days >= pd.Timestamp("1999-01-04")]
    x = pd.Series(np.linspace(0.85, 0.95, len(fx_days)), index=fx_days)
    macro = pd.DataFrame({"term": 1.0, "def": 0.5}, index=r_m.index)
    return Inputs(r_m, r_d, mkt_d, mkt_m, be_me, level, level, x, macro)


def test_panel_rows_labels_and_normalization() -> None:
    panel, daily = build(synthetic())
    months = panel.index.get_level_values("month")
    assert str(months.min()) == "1998-12"  # first month with 11 lagged returns for momentum
    assert panel[["mom", "rev", "vol1"]].notna().all().all()  # U_t requires these
    z = panel.filter(like="z_")
    assert z.notna().all().all() and z.abs().max().max() <= 1.0
    # beta needs 36 months: data start 1998-01, so it first exists in 2000-12. Before that it
    # is imputed to 0 and flagged.
    miss_beta = panel["miss_beta"].groupby(level="month").first()
    assert (miss_beta.iloc[:-1] == 1).all() and miss_beta.iloc[-1] == 0
    assert (panel["z_beta"].groupby(level="month").first().iloc[:-1] == 0).all()
    # Label currency: feature month 1998-12 (label Jan 1999) has no X_{1998-12} → USD;
    # from feature month 1999-01 (label Feb 1999) the label is in EUR.
    eur = panel["label_is_eur"].groupby(level="month").first()
    assert eur.iloc[0] == 0.0 and eur.iloc[1] == 1.0  # months 1998-12, 1999-01
    dm_sum = panel["r_next_dm"].groupby(level="month").sum().iloc[:-1]
    assert np.abs(dm_sum).max() < 1e-12  # demeaned within each month
    assert np.isnan(panel["r_next_dm"].xs(pd.Period("2000-12", "M"), level="month")).all()
    assert (panel["term"] == 1.0).all() and panel["mvol"].notna().all()
    assert "_MKT" in set(daily.index.get_level_values("asset"))
