"""The committed freeze file matches what the committed calibration outputs imply (§6.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase6"))
FREEZE = ROOT / "config" / "experiments" / "phase6_selected.yaml"


@pytest.mark.skipif(not FREEZE.exists(), reason="freeze file not yet written")
def test_freeze_file_reproduces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-deriving the selection from calibration_jobs.jsonl gives the committed file exactly."""
    from freeze_selection import freeze  # type: ignore[import-not-found]  # scripts/ not a package

    monkeypatch.chdir(ROOT)
    assert freeze() == yaml.safe_load(FREEZE.read_text("utf-8"))


@pytest.mark.skipif(not FREEZE.exists(), reason="freeze file not yet written")
def test_freeze_is_write_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import freeze_selection

    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit, match="write-once"):
        freeze_selection.main()
