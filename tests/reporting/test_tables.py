"""Phase 8 tables: formatting helpers and one file per table from the committed outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "reporting"))
import tables as tb  # type: ignore[import-not-found]


def test_eur_formats_sign_and_thousands() -> None:
    assert tb.eur(1234.4) == "1{,}234"
    assert tb.eur(-50000.0) == "$-$50{,}000"


def test_num_uses_a_math_minus() -> None:
    assert tb.num(-0.1612, 2) == "$-$0.16"
    assert tb.num(0.5, 3) == "0.500"


def test_tabular_has_booktabs_rules() -> None:
    t = tb.tabular("lr", ["a", "b"], [["x", "1"]])
    assert t.splitlines()[:4] == [r"\begin{tabular}{lr}", r"\toprule", r"a & b \\", r"\midrule"]
    assert r"x & 1 \\" in t and r"\bottomrule" in t


def test_tabular_group_line_sits_between_toprule_and_head() -> None:
    t = tb.tabular("lr", ["a", "b"], [["x", "1"]], group=r"& G \\").splitlines()
    assert t[1:4] == [r"\toprule", r"& G \\", r"a & b \\"]


@pytest.mark.parametrize("name", sorted(tb.TABLES))
def test_table_written(name: str, tmp_path: Path) -> None:
    p = tb.TABLES[name](tmp_path)
    text = p.read_text("utf-8")
    assert text.startswith("% generated") and text.count(r"\toprule") == 1
