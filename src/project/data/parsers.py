"""Parsers for the raw snapshot files (docs/math/data_layer.md §1).

Parsers are faithful: values keep the source's units. Conversion (e.g. French
percent returns → decimals) happens in later, separately tested stages.

Source units:
  French returns: percent per period · Average Firm Size: $ millions (as published) ·
  Sum of BE / Sum of ME: ratio · ECB: USD per 1 EUR · FRED yields: percent per year.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH_MISSING = (-99.99, -999.0)  # documented missing-value codes


@dataclass(frozen=True)
class FrenchSection:
    title: str | None  # None when no title line directly precedes the header
    frequency: str  # "M" (YYYYMM), "Y" (YYYY) or "D" (YYYYMMDD)
    data: pd.DataFrame  # index: PeriodIndex (M, Y) or DatetimeIndex (D)


def read_zip_text(path: Path) -> str:
    """Text of the single member of a French zip (latin-1, as published)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != 1:
            raise ValueError(f"expected one member in {path.name}, found {names}")
        return z.read(names[0]).decode("latin-1")


def _index(keys: list[str]) -> tuple[str, pd.Index]:
    lengths = {len(k) for k in keys}
    if len(lengths) != 1:
        raise ValueError(f"mixed date-key lengths in one section: {sorted(lengths)}")
    n = lengths.pop()
    if n == 6:
        return "M", pd.PeriodIndex([pd.Period(f"{k[:4]}-{k[4:]}", "M") for k in keys])
    if n == 4:
        return "Y", pd.PeriodIndex([pd.Period(k, "Y") for k in keys])
    if n == 8:
        return "D", pd.DatetimeIndex(pd.to_datetime(keys, format="%Y%m%d"))
    raise ValueError(f"unknown date-key length {n}")


def parse_french(text: str) -> list[FrenchSection]:
    """Split a Fama-French CSV into its sections; −99.99 and −999 become NaN."""
    lines = text.splitlines()
    sections: list[FrenchSection] = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith(","):
            i += 1
            continue
        prev = lines[i - 1].strip() if i > 0 else ""
        title = prev or None
        columns = [c.strip() for c in lines[i].split(",")[1:]]
        keys, rows = [], []
        i += 1
        while i < len(lines) and lines[i].strip() and lines[i].strip()[0].isdigit():
            parts = lines[i].split(",")
            keys.append(parts[0].strip())
            rows.append([float(p) for p in parts[1:]])
            i += 1
        if any(len(r) != len(columns) for r in rows):
            raise ValueError(f"ragged rows in section {title!r}")
        freq, idx = _index(keys)
        values = np.array(rows, dtype=float)
        values[np.isin(values, FRENCH_MISSING)] = np.nan
        sections.append(FrenchSection(title, freq, pd.DataFrame(values, idx, columns)))
    return sections


def french_section(sections: list[FrenchSection], title: str | None) -> pd.DataFrame:
    """Return the unique section with exactly this title (None selects the untitled one)."""
    hits = [s.data for s in sections if s.title == title]
    if len(hits) != 1:
        raise KeyError(f"expected one section titled {title!r}, found {len(hits)}")
    return hits[0]


def parse_ecb_usd_per_eur(text: str) -> pd.Series:
    """ECB EXR daily reference rate; asserts the series is USD per 1 EUR."""
    rows = list(csv.DictReader(io.StringIO(text)))
    for r in rows:
        if (r["KEY"], r["CURRENCY"], r["CURRENCY_DENOM"]) != ("EXR.D.USD.EUR.SP00.A", "USD", "EUR"):
            raise ValueError(f"unexpected ECB series: {r['KEY']}")
    obs = [(r["TIME_PERIOD"], r["OBS_VALUE"]) for r in rows if r["OBS_VALUE"].strip()]
    dates = pd.to_datetime([d for d, _ in obs])
    s = pd.Series([float(v) for _, v in obs], dates, name="usd_per_eur")
    if not (s > 0).all() or not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError("ECB series must be positive, sorted and unique by date")
    return s


def parse_fred_json(text: str, name: str) -> pd.Series:
    """FRED API fred/series/observations, file_type=json, monthly series without frequency
    aggregation (the same values as the graph CSV); '.' or empty means missing."""
    obs = json.loads(text)
    if obs.get("units", "lin") != "lin" or "observations" not in obs:
        raise ValueError("unexpected FRED API response (need units=lin and observations)")
    rows = obs["observations"]
    idx = pd.PeriodIndex([pd.Period(r["date"][:7], "M") for r in rows])
    vals = [float(r["value"]) if r["value"].strip() not in ("", ".") else np.nan for r in rows]
    return pd.Series(vals, idx, name=name)


def parse_fred_monthly(text: str) -> pd.Series:
    """FRED graph CSV (observation_date, VALUE); '.' or empty means missing."""
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    if header[0] != "observation_date" or len(header) != 2:
        raise ValueError(f"unexpected FRED header {header}")
    idx = pd.PeriodIndex([pd.Period(r[0][:7], "M") for r in body])
    vals = [float(r[1]) if r[1].strip() not in ("", ".") else np.nan for r in body]
    return pd.Series(vals, idx, name=header[1])
