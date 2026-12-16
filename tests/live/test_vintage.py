"""Live vintages (docs/math/live_record.md §2, §7 l1): the information-set cut and the trigger."""

from __future__ import annotations

import io
from pathlib import Path
from typing import IO
from urllib.request import Request

import numpy as np
import pandas as pd
import pytest

from project.data.panel import Inputs, build
from project.live import vintage as V

INDS = ["Agric", "Food", "Soda", "Beer", "Smoke", "Toys"]


def synthetic(seed: int = 0, end: str = "2003-12") -> Inputs:
    """A small vintage with every field of Inputs (shapes and index types as load_inputs)."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("1995-01", end, freq="M")
    days = pd.bdate_range("1995-01-02", pd.Period(end, "M").end_time.normalize())
    r_d = pd.DataFrame(0.01 * rng.standard_normal((len(days), len(INDS))), days, INDS)
    r_m = (1 + r_d).groupby(days.to_period("M")).prod() - 1
    r_m.index = pd.PeriodIndex(r_m.index, freq="M")
    mkt_d = r_d.mean(axis=1)
    mkt_m = r_m.mean(axis=1)
    years = pd.period_range("1995", end[:4], freq="Y")
    lvl = pd.DataFrame(np.exp(rng.standard_normal((len(months), len(INDS)))), months, INDS)
    x = pd.Series(0.9 + 0.01 * rng.standard_normal(len(days)), days)
    macro = pd.DataFrame(rng.standard_normal((len(months), 2)), months, ["term", "def"])
    return Inputs(r_m, r_d, mkt_d, mkt_m,
                  pd.DataFrame(rng.uniform(0.3, 1.5, (len(years), len(INDS))), years, INDS),
                  lvl, lvl.round(0) + 10, x, macro)  # fmt: skip


def test_restrict_has_nothing_after_m() -> None:
    m = pd.Period("2001-06", "M")
    r = V.restrict(synthetic(), m)
    for name in ("r_m", "mkt_m", "size", "nfirms", "macro"):
        assert pd.PeriodIndex(getattr(r, name).index).max() == m
    for name in ("r_d", "mkt_d", "x"):
        assert pd.DatetimeIndex(getattr(r, name).index).max() <= m.end_time
    assert pd.PeriodIndex(r.be_me.index).max().year == 2001


def test_features_at_or_before_m_do_not_depend_on_later_data() -> None:
    """Point-in-time property used by Proposition 1: features of months <= m built from F_m
    equal those built from the full vintage; labels are equal for months < m and unknown at m."""
    m = pd.Period("2002-03", "M")
    full, _ = build(synthetic())
    cut, _ = build(V.restrict(synthetic(), m))
    rows = full.index.get_level_values("month") <= m
    feats = [c for c in full.columns if not c.startswith(("r_next", "label"))]
    pd.testing.assert_frame_equal(cut[feats], full.loc[rows, feats], check_like=True)
    before = cut.index.get_level_values("month") < m
    pd.testing.assert_series_equal(
        cut.loc[before, "r_next_usd"], full.loc[rows][before]["r_next_usd"]
    )
    assert cut.loc[~before, "r_next_usd"].isna().all()


def test_last_complete_needs_ecb_through_the_last_us_day() -> None:
    inp = synthetic(end="2003-12")
    assert V.last_complete(inp) == pd.Period("2003-12", "M")
    short = V.restrict(inp, pd.Period("2003-12", "M"))
    short = Inputs(**{**vars(short), "x": short.x.loc[:"2003-12-30"]})
    assert V.last_complete(short) == pd.Period("2003-11", "M")
    no_fred = Inputs(**{**vars(inp), "macro": inp.macro.loc[: pd.Period("2003-11", "M")]})
    assert V.last_complete(no_fred) == pd.Period("2003-11", "M")


KEY = "k" * 32  # a fake FRED key


@pytest.fixture(autouse=True)
def fred_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", KEY)


def test_download_writes_a_self_contained_vintage(tmp_path: Path) -> None:
    urls: list[str] = []

    def opener(req: Request, timeout: float) -> IO[bytes]:
        urls.append(req.full_url)
        return io.BytesIO(b"payload")

    folder = V.download("2026-12-15", tmp_path, opener)
    assert folder == tmp_path / "2026-12-15"
    assert (folder / "MANIFEST.yaml").exists()
    assert (folder / "S1_ind49_monthly" / "2026-12-15" / "49_Industry_Portfolios_CSV.zip").exists()
    V.download("2026-12-15", tmp_path, opener)  # resumes: nothing overwritten, no error
    fred = [u for u in urls if "api.stlouisfed.org" in u]
    assert len(fred) == 4 and all(u.endswith(f"&api_key={KEY}") for u in fred)
    assert KEY not in (folder / "MANIFEST.yaml").read_text("utf-8")  # the key is never stored


def test_download_without_the_key_stops_before_fred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY")
    with pytest.raises(RuntimeError, match="FRED_API_KEY"):
        V.download("2026-12-15", tmp_path, lambda r, t: io.BytesIO(b"payload"))


def test_download_retries_a_network_error_and_keeps_finished_files(tmp_path: Path) -> None:
    calls: list[str] = []

    def flaky(req: Request, timeout: float) -> IO[bytes]:
        calls.append(req.full_url)
        if "fred" in req.full_url and not any("fred" in c for c in calls[:-1]):  # first FRED call
            raise TimeoutError("The read operation timed out")
        return io.BytesIO(b"payload")

    V.download("2026-12-15", tmp_path, flaky, wait=0.0)
    assert len(calls) == len(set(calls)) + 1  # only the failed file was fetched twice

    def down(req: Request, timeout: float) -> IO[bytes]:
        raise TimeoutError("down")

    with pytest.raises(TimeoutError):
        V.download("2026-12-16", tmp_path, down, tries=2, wait=0.0)
