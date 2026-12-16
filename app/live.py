"""Live-record data for the dashboard (docs/math/live_record.md §3, §7 l6). Read-only, descriptive.

The record lives on the branch ``live-record``, which only the scheduled Action writes. The page
reads the copy git already has (``git show origin/live-record:<file>``), so it never touches the
network; ``git fetch origin live-record`` brings it up to date. The environment variable
LIVE_DIR may point at a folder with the same files instead (tests, a local worktree).
Nothing is computed here beyond reshaping: the scores are the Action's own scores_*.csv.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import results as rs

REF = "origin/live-record"
C0S = [50.0, 500.0, 5000.0, 50000.0]  # live_record.md §4
GAMMAS = [2.0, 5.0, 10.0]
MARKET = {"_MKT": "Whole market"}  # P0's fund and P4's market leg, in plain words


def _git(*args: str) -> str | None:
    r = subprocess.run(["git", *args], cwd=rs.ROOT, capture_output=True, text=True,
                       encoding="utf-8")  # fmt: skip
    return r.stdout if r.returncode == 0 else None


def _text(name: str) -> str | None:
    if folder := os.environ.get("LIVE_DIR"):
        p = Path(folder) / name
        return p.read_text("utf-8") if p.exists() else None
    return _git("show", f"{REF}:{name}")


def _csv(name: str) -> pd.DataFrame:
    t = _text(name)
    return pd.read_csv(io.StringIO(t)) if t and t.strip() else pd.DataFrame()


@dataclass(frozen=True)
class Live:
    record: list[dict[str, Any]] = field(default_factory=list)
    monthly: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    ic: pd.DataFrame = field(default_factory=pd.DataFrame)
    source: str = ""  # where it was read from, for the caption

    @property
    def decides(self) -> list[dict[str, Any]]:
        return [e for e in self.record if e["kind"] == "decide"]

    @property
    def settled(self) -> list[str]:
        return [e["month"] for e in self.record if e["kind"] == "settle"]


def load() -> Live:
    text = _text("record.jsonl")
    if not text:
        return Live()
    if folder := os.environ.get("LIVE_DIR"):
        src = f"folder {folder}"
    else:
        sha = (_git("rev-parse", "--short", REF) or "?").strip()
        when = (_git("log", "-1", "--format=%cs", REF) or "?").strip()
        src = f"branch live-record at {sha} ({when})"
    return Live([json.loads(x) for x in text.splitlines() if x], _csv("scores_monthly.csv"),
                _csv("scores_summary.csv"), _csv("scores_ic.csv"), src)  # fmt: skip


def key(policy: str, c0: float, gamma: float) -> str:
    return f"{policy}|{c0:g}|{gamma:g}"


def holdings(entry: dict[str, Any], c0: float, gamma: float) -> pd.DataFrame:
    """What each policy would hold in the decided month: EUR per asset and cash, with shares."""
    rows = []
    for p in rs.NAMES:
        acct = entry["intended"][key(p, c0, gamma)]
        parts = {MARKET.get(a, a): v for a, v in acct["eur"].items()} | {"Cash": acct["cash"]}
        total = sum(parts.values())
        rows += [{"policy": p, "asset": a, "eur": v, "share": v / total}
                 for a, v in parts.items() if abs(v) > 0.005]  # fmt: skip
    return pd.DataFrame(rows)


def paths(lv: Live, c0: float, gamma: float) -> pd.DataFrame:
    """Account values by settled month at one capital and risk profile, with the money paid in."""
    m = lv.monthly
    if m.empty:
        return m
    d = m[(m.c0 == c0) & (m.gamma == gamma)].copy()
    d["paid"] = d.groupby("policy")["flow"].cumsum()
    return d[["month", "policy", "value", "paid", "twr", "prospective"]]
