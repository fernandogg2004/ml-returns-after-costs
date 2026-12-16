"""Tests for project.data.holdout: fixed bounds, write-once config, and the access guard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from project.data.holdout import guard, guard_daily, read_holdout, write_snapshot_config


def test_bounds_written_once_and_read_back(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.yaml"
    manifest.write_text("[]", encoding="utf-8")
    cfg = tmp_path / "data_snapshot.yaml"
    h = write_snapshot_config(cfg, "2026-11-19", pd.Period("2026-09", "M"), manifest)
    assert (h.start, h.end) == (pd.Period("2023-10", "M"), pd.Period("2026-09", "M"))  # 36 months
    assert read_holdout(cfg) == h
    with pytest.raises(FileExistsError):
        write_snapshot_config(cfg, "2026-12-01", pd.Period("2026-10", "M"), manifest)


def _panel() -> pd.DataFrame:
    # Includes feature month 2026-09 = M_end (label month after H): its features are holdout
    # data, so it must be locked too. This case leaked in the first real-data run.
    months = pd.PeriodIndex(["2023-07", "2023-08", "2023-09", "2023-10", "2026-09"], freq="M")
    idx = pd.MultiIndex.from_product([months, ["A"]], names=["month", "industry"])
    return pd.DataFrame({"v": range(5)}, index=idx)


def test_guard_drops_rows_whose_label_month_is_in_holdout(tmp_path: Path) -> None:
    manifest = tmp_path / "m.yaml"
    manifest.write_text("[]", encoding="utf-8")
    h = write_snapshot_config(tmp_path / "c.yaml", "d", pd.Period("2026-09", "M"), manifest)
    kept = guard(_panel(), h)
    # Feature month 2023-08 has label 2023-09 (kept); 2023-09 has label 2023-10 (in H, dropped).
    assert [str(m) for m in kept.index.get_level_values("month")] == ["2023-07", "2023-08"]
    log = tmp_path / "access.log"
    with pytest.raises(ValueError, match="reason"):
        guard(_panel(), h, allow=True, log=log)
    assert len(guard(_panel(), h, allow=True, reason="final evaluation", log=log)) == 5
    assert log.read_text(encoding="utf-8").strip().endswith("final evaluation")


def test_guard_daily(tmp_path: Path) -> None:
    manifest = tmp_path / "m.yaml"
    manifest.write_text("[]", encoding="utf-8")
    h = write_snapshot_config(tmp_path / "c.yaml", "d", pd.Period("2026-09", "M"), manifest)
    days = pd.DataFrame({"r": [0.0, 0.0]}, index=pd.to_datetime(["2023-09-29", "2023-10-02"]))
    assert list(guard_daily(days, h).index) == [pd.Timestamp("2023-09-29")]


def _repo(tmp_path: Path) -> tuple[Path, str]:
    """A git repo with src/a.py committed, then the freeze naming that commit, committed."""
    import subprocess

    def git(*a: str) -> str:
        r = subprocess.run(["git", *a], cwd=tmp_path, capture_output=True, text=True, check=True)
        return r.stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "code")
    code = git("rev-parse", "HEAD")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/holdout_freeze.yaml").write_text(f"code_commit: {code}\n", "utf-8")
    git("add", ".")
    git("commit", "-qm", "freeze")
    return tmp_path, code


def test_open_holdout_accepts_committed_freeze(tmp_path: Path) -> None:
    from project.data.holdout import open_holdout

    root, _ = _repo(tmp_path)
    reason = open_holdout(root)
    assert reason.startswith("h4h holdout run; freeze sha256=")


@pytest.mark.parametrize("change", ["freeze_dirty", "code_dirty", "code_committed", "untracked"])
def test_open_holdout_refuses(tmp_path: Path, change: str) -> None:
    import subprocess

    from project.data.holdout import open_holdout

    root, _ = _repo(tmp_path)
    if change == "freeze_dirty":
        (root / "config/holdout_freeze.yaml").write_text("code_commit: HEAD\n", "utf-8")
    elif change == "untracked":
        subprocess.run(["git", "rm", "-q", "--cached", "config/holdout_freeze.yaml"], cwd=root,
                       check=True)  # fmt: skip
        subprocess.run(["git", "commit", "-qm", "untrack"], cwd=root, check=True)
    else:
        (root / "src/a.py").write_text("x = 2\n", encoding="utf-8")
        if change == "code_committed":  # a code change after the freeze, even committed
            subprocess.run(["git", "commit", "-qam", "edit"], cwd=root, check=True)
    with pytest.raises(PermissionError):
        open_holdout(root)
