"""XLM workbook parser tests (docs/math/spreads.md §5.1-5.2), on small synthetic workbooks."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from project.data.xlm import intraday_xlm, monthly_xlm, read_sheets

Cells = list[list[str | float | None]]  # rows of cells, starting at column A

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
RNS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def write_xlsx(path: Path, sheets: dict[str, Cells], inline: bool = False) -> Path:
    """Minimal SpreadsheetML: strings shared (or inline), numbers as values."""
    strings: list[str] = []
    parts = {}
    for n, rows in enumerate(sheets.values(), start=1):
        xml = []
        for i, row in enumerate(rows, start=1):
            cells = []
            for j, v in enumerate(row):
                ref = f"{chr(65 + j)}{i}"
                if v is None:
                    continue
                if isinstance(v, float):
                    cells.append(f'<c r="{ref}"><v>{v!r}</v></c>')
                elif inline:
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
                else:
                    strings.append(escape(v))
                    cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
            xml.append(f'<row r="{i}">{"".join(cells)}</row>')
        parts[f"xl/worksheets/sheet{n}.xml"] = (
            f"<worksheet {NS}><sheetData>{''.join(xml)}</sheetData></worksheet>"
        )
    names = "".join(
        f'<sheet name="{k}" sheetId="{n}" r:id="rId{n}"/>' for n, k in enumerate(sheets, 1)
    )
    parts["xl/workbook.xml"] = f"<workbook {NS} {RNS}><sheets>{names}</sheets></workbook>"
    rels = "".join(
        f'<Relationship Id="rId{n}" Target="{"/xl/" if n % 2 else ""}worksheets/sheet{n}.xml"/>'
        for n in range(1, len(sheets) + 1)
    )  # alternate absolute and relative targets, as both occur in the wild
    parts["xl/_rels/workbook.xml.rels"] = f"<Relationships>{rels}</Relationships>"
    if strings:
        si = "".join(f"<si><t>{s}</t></si>" for s in strings)
        parts["xl/sharedStrings.xml"] = f"<sst {NS}>{si}</sst>"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in parts.items():
            z.writestr(k, v)
    return path


NOTE = "* Xetra Liquidity Measure (XLM) measures implicit costs (EUR 100,000 roundtrip)."
OLD: Cells = [  # 2020-10 layout: no ticker, no currency, header 'XLM*'
    ["XTF Segment"],
    ["XTF Exchange Traded Funds", "ISIN", "Product Family", "XLM*"],
    [None, None, None, "100000"],
    ["iShares Core S&P 500", "IE00B5BMR087", "iShares", 3.2219],
    ["Some ETF", "DE0005933931", "iShares", "-"],  # placeholder -> missing
    [NOTE],
]
NEW: Cells = [  # 2022-10 layout: ticker and currency columns, XLM elsewhere
    [None, "Monthly Report"],
    [None, "Product Name", "ISIN", "Xetra Ticker", "Trd Cry", "Xetra Liquidity Measure (XLM)*"],
    [None, "iShares Core S&P 500", "IE00B5BMR087", "SXR8", "EUR", 3.7],
    [None, "abrdn RE", "IE000GGQK173", "R8TA", "USD", 9.9],  # USD line: dropped
    [None, "abrdn RE", "IE000GGQK173", "R8T", "EUR", 8.8],
]
OVERVIEW: Cells = [["Product Name", "ISIN", "XLM in bp (100k)"]]
IXLM: Cells = [
    ["Product Name", "ISIN", "Xetra Ticker", "Trading Currency", "16:30 - 17:00", "17:00 - 17:30"],
    ["iShares Core S&P 500", "IE00B5BMR087", "SXR8", "EUR", 2.0, 2.5],
]


def test_old_layout_by_header_text_and_placeholder(tmp_path: Path) -> None:
    sh = read_sheets(write_xlsx(tmp_path / "o.xlsx", {"XTF Exchange Traded Funds": OLD}))
    assert monthly_xlm(sh) == {"IE00B5BMR087": 3.2219}
    assert intraday_xlm(sh) == {}


def test_new_layout_eur_line_and_intraday_bins(tmp_path: Path) -> None:
    sheets = {"Overview": OVERVIEW, "Exchange Traded Funds": NEW, "iXLM ETF": IXLM}
    sh = read_sheets(write_xlsx(tmp_path / "n.xlsx", sheets, inline=True))
    assert monthly_xlm(sh) == {"IE00B5BMR087": 3.7, "IE000GGQK173": 8.8}
    assert intraday_xlm(sh) == {"IE00B5BMR087": {"16:30 - 17:00": 2.0, "17:00 - 17:30": 2.5}}


def test_month_without_xlm_column_is_empty(tmp_path: Path) -> None:
    no_xlm = [row[:3] for row in OLD]
    sh = read_sheets(write_xlsx(tmp_path / "x.xlsx", {"XTF Exchange Traded Funds": no_xlm}))
    assert monthly_xlm(sh) == {}


def test_unstated_order_size_is_an_error(tmp_path: Path) -> None:
    sh = read_sheets(write_xlsx(tmp_path / "s.xlsx", {"Exchange Traded Funds": NEW}))
    with pytest.raises(ValueError, match="order size"):
        monthly_xlm(sh)


def test_duplicate_lines_merged_if_equal_dropped_if_not(tmp_path: Path) -> None:
    same = [*OLD[:4], OLD[3], OLD[5]]
    sh = read_sheets(write_xlsx(tmp_path / "a.xlsx", {"XTF Exchange Traded Funds": same}))
    assert monthly_xlm(sh) == {"IE00B5BMR087": 3.2219}
    differ = [*OLD[:4], [*OLD[3][:3], 9.0], OLD[5]]
    sh = read_sheets(write_xlsx(tmp_path / "b.xlsx", {"XTF Exchange Traded Funds": differ}))
    assert monthly_xlm(sh) == {}


RAW = Path(__file__).parents[2] / "data" / "raw" / "deutsche_boerse_etf_stats"
HAND = [  # (file, ISIN, value read cell by cell from the XML, one per layout family)
    ("20201031-ETF-ETP-Statistic.xlsx", "IE00B5BMR087", 3.2219090909090902),  # K14
    ("20230929-ETF-ETP-Statistic.xlsx", "DE0005933956", 3.6863333333333301),  # N8
    ("20230929-ETF-ETP-Statistic.xlsx", "IE00B4L5Y983", 2.1736666666666702),  # N9
]


@pytest.mark.skipif(not RAW.exists(), reason="raw snapshot not present (git-ignored)")
@pytest.mark.parametrize(("name", "isin", "value"), HAND)
def test_hand_checked_cells_in_real_files(name: str, isin: str, value: float) -> None:
    assert monthly_xlm(read_sheets(RAW / name))[isin] == value
