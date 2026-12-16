"""Final-holdout definition and lock (preregistration §1.3; data_layer.md §1, §7.2).

The holdout H is the last 36 months up to M_end, fixed once in config/data_snapshot.yaml
when the panel is first built. A panel row (feature month t) touches H when its label month
t+1 is at or after the start of H (this includes t = M_end, whose features are holdout data);
such rows are dropped on load unless access is explicitly requested with a reason, and every
such access is appended to experiments/holdout_access.log.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

HOLDOUT_MONTHS = 36


@dataclass(frozen=True)
class Holdout:
    start: pd.Period
    end: pd.Period

    def touches(self, feature_months: pd.PeriodIndex) -> pd.Series:
        """True where the label month t+1 is at or after the holdout start.

        No upper bound: a row whose feature month is in H (e.g. t = M_end, label unknown)
        is built from holdout-period data and must be locked too.
        """
        return pd.Series(feature_months + 1 >= self.start, index=feature_months)


def write_snapshot_config(
    path: Path, snapshot_date: str, m_end: pd.Period, manifest: Path
) -> Holdout:
    """Write the snapshot config once; refuse to overwrite (the holdout must never move)."""
    if path.exists():
        raise FileExistsError(f"{path} exists; the holdout is already fixed")
    h = Holdout(m_end - (HOLDOUT_MONTHS - 1), m_end)
    cfg = {
        "snapshot_date": snapshot_date,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "m_end": str(m_end),
        "holdout_start": str(h.start),
        "holdout_end": str(h.end),
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return h


def read_holdout(path: Path) -> Holdout:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Holdout(pd.Period(cfg["holdout_start"], "M"), pd.Period(cfg["holdout_end"], "M"))


def guard(
    panel: pd.DataFrame,
    holdout: Holdout,
    *,
    allow: bool = False,
    reason: str | None = None,
    log: Path = Path("experiments/holdout_access.log"),
) -> pd.DataFrame:
    """Drop rows touching H, or return them only with ``allow`` + ``reason`` (logged)."""
    months = pd.PeriodIndex(panel.index.get_level_values("month"))
    touching = holdout.touches(months).to_numpy()
    if not allow:
        return panel.loc[~touching]
    if not reason:
        raise ValueError("holdout access requires a reason")
    _log_access(log, reason)
    return panel  # all rows, access logged


def guard_daily(
    daily: pd.DataFrame,
    holdout: Holdout,
    *,
    allow: bool = False,
    reason: str | None = None,
    log: Path = Path("experiments/holdout_access.log"),
) -> pd.DataFrame:
    """Daily rows dated on/after the first day of H are dropped unless access is logged."""
    if not allow:
        return daily.loc[pd.DatetimeIndex(daily.index) < holdout.start.start_time]
    if not reason:
        raise ValueError("holdout access requires a reason")
    _log_access(log, reason)
    return daily


FREEZE = Path("config/holdout_freeze.yaml")
FROZEN_PATHS = ("src", "scripts", "config")


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def open_holdout(root: Path = Path("."), freeze: Path = FREEZE) -> str:
    """The one-flag guard of diagnostics.md §7: the reason string that unlocks H, or raise.

    H opens only if (a) the freeze file is tracked and has no uncommitted change, (b) no file
    under src/, scripts/ or config/ has an uncommitted change, and (c) none changed between the
    commit named by the freeze's ``code_commit`` and HEAD (the freeze file itself excepted).
    The returned reason carries the freeze file's SHA-256 and HEAD, so the access log pins both.
    """
    if _git(root, "ls-files", "--error-unmatch", freeze.as_posix()).returncode != 0:
        raise PermissionError(f"{freeze} is not committed")
    dirty = _git(root, "status", "--porcelain", "--", freeze.as_posix(), *FROZEN_PATHS).stdout
    if dirty.strip():
        raise PermissionError(f"uncommitted changes under the frozen paths: {dirty.split()}")
    cfg = yaml.safe_load((root / freeze).read_text(encoding="utf-8"))
    base = str(cfg["code_commit"])
    diff = _git(root, "diff", "--name-only", base, "HEAD", "--", *FROZEN_PATHS,
                f":(exclude){freeze.as_posix()}")  # fmt: skip
    if diff.returncode != 0:
        raise PermissionError(f"code_commit {base} is not a commit: {diff.stderr.strip()}")
    if diff.stdout.strip():
        raise PermissionError(f"code changed after the freeze: {diff.stdout.split()}")
    sha = hashlib.sha256((root / freeze).read_bytes()).hexdigest()
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    return f"h4h holdout run; freeze sha256={sha}; HEAD={head}"


def _log_access(log: Path, reason: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC).isoformat(timespec='seconds')}\t{reason}\n")
