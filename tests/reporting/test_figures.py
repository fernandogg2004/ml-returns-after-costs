"""Phase 8 figures: each function writes a PDF and a PNG from the committed outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "reporting"))
import figures as fg  # type: ignore[import-not-found]


def test_paid_is_c0_plus_contributions() -> None:
    assert np.allclose(fg.paid(np.array([50.0, 1000.0])), [12_050.0, 13_000.0])


@pytest.mark.parametrize("name", sorted(fg.FIGURES))
def test_figure_writes_pdf_and_png(name: str, tmp_path: Path) -> None:
    fg.style()
    paths = fg.FIGURES[name](tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".png"}
    assert all(p.stat().st_size > 1000 for p in paths)
