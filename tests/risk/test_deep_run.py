"""H3 walk-forward split and refit (h3_deep_volatility.md §4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from project.risk import deep_run as R
from project.risk.deep_data import Samples


def panel(origins: pd.PeriodIndex, seed: int = 0, length: int = 10) -> Samples:
    rng = np.random.default_rng(seed)
    n = len(origins)
    z = rng.standard_normal((n, length))
    x = np.stack([z, np.abs(z)], 2).astype(np.float32)
    s2, nn = np.full(n, 1e-4), np.full(n, 21.0)
    rv = nn * s2 * np.exp(np.abs(z[:, -2:]).mean(1) - 0.8) * rng.chisquare(50, n) / 50
    return Samples(origins, np.array(["A"] * n), x, s2, nn, rv)


def test_split_dates_and_purge() -> None:
    o = pd.period_range("1980-01", "2001-12", freq="M")
    tr, va, te = R.split(panel(o), 2000)
    assert str(tr.origin.min() + 1) == "1990-01" and str(tr.origin.max() + 1) == "1997-12"
    assert str(va.origin.min() + 1) == "1998-01" and str(va.origin.max() + 1) == "1999-12"
    assert str(te.origin.min()) == "1999-12" and str(te.origin.max()) == "2000-11"
    assert (tr.origin + 1).max() < (va.origin + 1).min() and (va.origin + 1).max() < (
        te.origin + 1
    ).min()


def test_run_year_is_deterministic_and_worker_free() -> None:
    o = pd.period_range("1985-01", "1995-12", freq="M").repeat(6)
    s = panel(pd.PeriodIndex(o, freq="M"))
    kw = {"hidden": (4, 8), "seeds": (0, 1), "max_epochs": 4, "patience": 2}
    a = R.run_year("lstm", s, 1995, workers=1, **kw)  # type: ignore[arg-type]
    b = R.run_year("lstm", s, 1995, workers=2, **kw)  # type: ignore[arg-type]
    assert a.hidden == b.hidden and np.array_equal(a.h, b.h) and a.val_qlike == b.val_qlike
    assert len(a.h) == 12 * 6 and np.all(a.h > 0)
    df = R.as_frame([a])
    assert list(df.columns) == ["origin", "industry", "h", "rv_next", "year", "hidden"]
