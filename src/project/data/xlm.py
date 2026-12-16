"""Parser for Deutsche Börse's monthly "ETF & ETP Statistic" workbooks (docs/math/spreads.md §2).

Returns, per ETF ISIN, the Xetra Liquidity Measure XLM(V) and its half-hourly intraday version
(iXLM), as published: bp, round trip, V = EUR 100,000. Halving to a one-way cost is the caller's
job (spreads.md §4). The layout changes across months (sheet names, column order, a ticker column
only from 2021-12), so sheets are found by name and columns by header text, never by position.
Standard library only: an .xlsx file is a zip of XML parts (ECMA-376, SpreadsheetML).
"""

from __future__ import annotations

import contextlib
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

_M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_COL = re.compile(r"[A-Z]+")
_ISIN = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")
_BIN = re.compile(r"\d\d:\d\d - \d\d:\d\d")
_SIZE = re.compile(r"100,000|\(100k\)")  # how the workbooks state V = EUR 100,000
Row = dict[str, str]  # column letters -> cell text (empty cells omitted)


def read_sheets(path: Path) -> dict[str, list[Row]]:
    """Every sheet of the workbook as a list of rows (one per <row> element, in order)."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in si.iter(_M + "t")) for si in sst.findall(_M + "si")
            ]
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target", "") for r in rels}
        out: dict[str, list[Row]] = {}
        for s in ET.fromstring(z.read("xl/workbook.xml")).iter(_M + "sheet"):
            part = target[s.get(_R)]
            part = part[1:] if part.startswith("/") else "xl/" + part  # absolute or relative
            out[s.get("name", "")] = _rows(ET.fromstring(z.read(part)), shared)
    return out


def _rows(sheet: ET.Element, shared: list[str]) -> list[Row]:
    rows: list[Row] = []
    for r in sheet.iter(_M + "row"):
        row: Row = {}
        for c in r.findall(_M + "c"):
            kind = c.get("t")
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(_M + "t"))
            else:
                v = c.find(_M + "v")
                if v is None or v.text is None:
                    continue
                text = shared[int(v.text)] if kind == "s" else v.text
            col = _COL.match(c.get("r", ""))
            if col is None:
                raise ValueError("cell without an A1 reference")
            if text.strip():
                row[col.group()] = text
        rows.append(row)
    return rows


def _header(rows: list[Row]) -> tuple[int, Row, str]:
    """Index and cells of the table header (first row with an 'ISIN' cell), and that column."""
    for i, row in enumerate(rows):
        for col, text in row.items():
            if text.strip() == "ISIN":
                return i, row, col
    raise ValueError("no header row with an 'ISIN' cell")


def _table(rows: list[Row], value_cols: list[str]) -> dict[str, dict[str, float]]:
    """ISIN -> {value column: number} for the EUR line(s) of each fund; non-numeric cells skipped.

    Several EUR lines of one ISIN (one fund, several tickers) are merged if their values agree;
    an ISIN whose lines disagree is dropped as ambiguous rather than picked arbitrarily.
    """
    i, head, isin_col = _header(rows)
    cur = next((c for c, t in head.items() if t.strip() in ("Trd Cry", "Trading Currency")), None)
    out: dict[str, dict[str, float]] = {}
    ambiguous: set[str] = set()
    for row in rows[i + 1 :]:
        isin = row.get(isin_col, "").strip()
        if not _ISIN.fullmatch(isin) or (cur is not None and row.get(cur, "").strip() != "EUR"):
            continue
        vals: dict[str, float] = {}
        for col in value_cols:
            with contextlib.suppress(KeyError, ValueError):  # empty, or a placeholder such as '-'
                vals[col] = float(row[col])
        if isin in out and out[isin] != vals:  # e.g. two EUR listings of one fund that disagree
            ambiguous.add(isin)
        out[isin] = vals
    return {k: v for k, v in out.items() if k not in ambiguous}


def monthly_xlm(sheets: dict[str, list[Row]]) -> dict[str, float]:
    """ISIN -> monthly XLM (bp, EUR 100,000 round trip); {} if the month has no XLM column."""
    rows = next(v for k, v in sheets.items() if k.endswith("Exchange Traded Funds"))
    _, head, _ = _header(rows)
    cols = [c for c, t in head.items() if "XLM" in t]
    if not cols:
        return {}
    if len(cols) > 1:
        raise ValueError(f"several XLM columns: {cols}")
    notes = [t for sh in sheets.values() for r in sh for t in r.values() if "XLM" in t]
    if not any(_SIZE.search(t) for t in notes):
        raise ValueError("order size EUR 100,000 not stated; the measure may have changed")
    return {k: v[cols[0]] for k, v in _table(rows, cols).items() if cols[0] in v}


def intraday_xlm(sheets: dict[str, list[Row]]) -> dict[str, dict[str, float]]:
    """ISIN -> {'17:00 - 17:30': iXLM bp, ...} for ETFs; {} if the month has no iXLM sheet."""
    name = next((k for k in ("iXLM ETF", "iXLM") if k in sheets), None)
    if name is None:
        return {}
    rows = sheets[name]
    _, head, _ = _header(rows)
    bins = {c: t.strip() for c, t in head.items() if _BIN.fullmatch(t.strip())}
    return {k: {bins[c]: x for c, x in v.items()} for k, v in _table(rows, list(bins)).items()}
