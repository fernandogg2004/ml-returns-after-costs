"""Tests for project.data.parsers on small synthetic files that copy the real layouts."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project.data.parsers import (
    french_section,
    parse_ecb_usd_per_eur,
    parse_fred_json,
    parse_fred_monthly,
    parse_french,
    read_zip_text,
)

# Mirrors 49_Industry_Portfolios.csv (titled sections, trailing spaces) and the untitled
# first section of F-F_Research_Data_Factors.csv. CRLF line endings, as published.
FRENCH = "\r\n".join(
    [
        "This file was created using the 202609 CRSP database.",
        "",
        ",Mkt-RF,RF",
        "202608,   1.50,   0.40",
        "202609,  -2.00,   0.41",
        "",
        "  Average Value Weighted Returns -- Monthly",
        ",Agric,Food ,Soda ",
        "202608,   2.23,   2.71, -99.99",
        "202609,   0.10,  -1.00,   3.00",
        "",
        "",
        "  Sum of BE / Sum of ME",
        ",Agric,Food,Soda",
        "  2024,   0.50,   0.60, -999",
        "  2025,   0.55,   0.65,   0.70",
        "",
        "Copyright 2026 Eugene F. Fama and Kenneth R. French",
    ]
)


def test_french_sections_titles_frequencies_and_missing() -> None:
    secs = parse_french(FRENCH)
    assert [(s.title, s.frequency) for s in secs] == [
        (None, "M"),
        ("Average Value Weighted Returns -- Monthly", "M"),
        ("Sum of BE / Sum of ME", "Y"),
    ]
    vw = french_section(secs, "Average Value Weighted Returns -- Monthly")
    assert list(vw.columns) == ["Agric", "Food", "Soda"]  # trailing spaces stripped
    assert vw.index[0] == pd.Period("2026-08", "M")
    assert np.isnan(vw["Soda"].iloc[0])  # 2026-08: -99.99 → NaN
    assert vw["Food"].iloc[1] == -1.00  # 2026-09: units unchanged (percent)
    bm = french_section(secs, "Sum of BE / Sum of ME")
    assert bm.index[0] == pd.Period("2024", "Y")
    assert np.isnan(bm["Soda"].iloc[0])  # 2024: -999 → NaN
    assert french_section(secs, None)["RF"].iloc[1] == 0.41


def test_french_daily_keys_and_errors() -> None:
    daily = parse_french(",A,B\n20260929, 1.0, 2.0\n20260930, 3.0, 4.0\n")[0]
    assert daily.frequency == "D" and daily.data.index[-1] == pd.Timestamp("2026-09-30")
    with pytest.raises(ValueError, match="mixed"):
        parse_french(",A\n202609, 1.0\n2026, 2.0\n")
    with pytest.raises(ValueError, match="ragged"):
        parse_french(",A,B\n202609, 1.0\n")
    with pytest.raises(KeyError):
        french_section(parse_french(FRENCH), "No such section")


def test_read_zip_text_single_member(tmp_path: Path) -> None:
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.csv", "Agric,Smoke ±\r\n".encode("latin-1"))
    assert read_zip_text(p) == "Agric,Smoke ±\r\n"
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("y.csv", "extra")
    with pytest.raises(ValueError, match="one member"):
        read_zip_text(p)


ECB_HEADER = "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE"


def test_ecb_parse_and_direction_guard() -> None:
    text = "\n".join(
        [
            ECB_HEADER,
            "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,1999-01-04,1.1789",
            "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,1999-01-05,",  # no fixing
            "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,1999-01-06,1.1743",
        ]
    )
    s = parse_ecb_usd_per_eur(text)
    assert len(s) == 2 and s.iloc[0] == 1.1789 and s.name == "usd_per_eur"
    inverted = text.replace("D,USD,EUR,", "D,EUR,USD,")  # wrong quotation direction
    with pytest.raises(ValueError, match="unexpected ECB series"):
        parse_ecb_usd_per_eur(inverted)


def test_fred_parse_missing_and_header() -> None:
    s = parse_fred_monthly("observation_date,GS10\n2026-09-01,4.90\n2026-10-01,.\n")
    assert s.name == "GS10" and s.index[0] == pd.Period("2026-09", "M")
    assert s.iloc[0] == 4.90 and np.isnan(s.iloc[1])
    with pytest.raises(ValueError, match="FRED header"):
        parse_fred_monthly(io.StringIO("DATE,GS10\n2026-09-01,4.9\n").read())


def test_fred_api_json_matches_the_graph_csv() -> None:
    """D-013: the API's observations give the same monthly series as the graph CSV."""
    api = (
        '{"units":"lin","observations":['
        '{"realtime_start":"2026-12-15","realtime_end":"2026-12-15","date":"2026-09-01",'
        '"value":"4.90"},{"realtime_start":"2026-12-15","realtime_end":"2026-12-15",'
        '"date":"2026-10-01","value":"."}]}'
    )
    a = parse_fred_json(api, "GS10")
    b = parse_fred_monthly("observation_date,GS10\n2026-09-01,4.90\n2026-10-01,.\n")
    pd.testing.assert_series_equal(a, b)
    with pytest.raises(ValueError, match="units=lin"):
        parse_fred_json('{"units":"pch","observations":[]}', "GS10")
