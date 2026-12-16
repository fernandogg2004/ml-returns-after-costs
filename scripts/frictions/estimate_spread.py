"""Half-spread calibration S0-S3 from Deutsche Börse XLM workbooks (docs/math/spreads.md).

Window 2020-10 .. 2023-09 (pre-holdout, D-006); files outside it are ignored. The first run
writes config/spread_snapshot.yaml (URL, bytes, SHA-256 per file); later runs verify it and stop
on any mismatch. Output: experiments/spread/estimate.yaml and one calibration row in
experiments/log.csv (a calibration, not a test: spreads.md §1).

Run:  python scripts/frictions/estimate_spread.py
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from project.data.xlm import intraday_xlm, monthly_xlm, read_sheets
from project.frictions.spread import GroupEstimate, group_estimate, one_way, scenarios

RAW = Path("data/raw/deutsche_boerse_etf_stats")
URLS = Path("data/raw/deutsche_boerse_etf_stats_urls.txt")
MANIFEST = Path("config/spread_snapshot.yaml")
OUT, LOG = Path("experiments/spread"), Path("experiments/log.csv")
FIRST, LAST = pd.Period("2020-10", "M"), pd.Period("2023-09", "M")
CLOSE_BIN = "17:00 - 17:30"
P0 = "IE00B5BMR087"  # iShares Core S&P 500 UCITS ETF USD (Acc)
SECTORS = [  # the 10 iShares S&P 500 sector UCITS ETFs in the files (spreads.md §2)
    "IE00BDDRF478", "IE00B4MCHD36", "IE00B40B8R38", "IE00B42NKQ00", "IE00B4JNQZ49",
    "IE00B43HR379", "IE00B4LN9N13", "IE00B3WJKG14", "IE00B4MKCJ84", "IE00B4KBBD01",
]  # fmt: skip


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def files_in_window() -> dict[pd.Period, Path]:
    """Report month (from the YYYYMMDD file prefix) -> file, for the 36 months of the window."""
    out = {}
    for f in sorted(RAW.glob("*.xlsx")):
        m = pd.Period(f.name[:6], "M")
        if FIRST <= m <= LAST:
            out[m] = f
    expected = (LAST - FIRST).n + 1
    if len(out) != expected:
        raise SystemExit(f"expected {expected} monthly files, found {len(out)}")
    return out


def check_manifest(files: dict[pd.Period, Path]) -> str:
    """Write the manifest on the first run, else verify it; return its short hash."""
    found = {
        f.name: (f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest())
        for f in files.values()
    }
    if MANIFEST.exists():
        stored = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["files"]
        if {r["file"]: (r["bytes"], r["sha256"]) for r in stored} != found:
            raise SystemExit(f"raw files differ from {MANIFEST}")
    else:
        urls = {Path(u).name: u for u in URLS.read_text().split()}
        rows = [{"file": n, "bytes": b, "sha256": h, "url": urls[n]} for n, (b, h) in found.items()]
        doc = {
            "source": "Deutsche Börse, monthly ETF & ETP Statistic, cashmarket.deutsche-boerse.com",
            "downloaded_on": "2026-11-20",
            "approved": "user, 2026-11-20 (D-006)",
            "files": rows,
        }
        text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
        MANIFEST.write_text(text, encoding="utf-8", newline="\n")
    # hash LF-normalized bytes, so the identifier is the same on every platform and checkout
    return hashlib.sha256(MANIFEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _detail(e: GroupEstimate) -> dict[str, Any]:
    return {
        "s": e.s,
        "iqr_months": list(e.iqr_months),
        "iqr_etfs": list(e.iqr_etfs) if e.iqr_etfs else None,
        "months_min": min(e.n_months.values()),
    }


def main() -> None:
    files = files_in_window()
    snap = check_manifest(files)
    xlm, close = {}, {}
    for m, f in files.items():
        sh = read_sheets(f)
        xlm[m] = monthly_xlm(sh)
        close[m] = {k: v[CLOSE_BIN] for k, v in intraday_xlm(sh).items() if CLOSE_BIN in v}
    cols = [P0, *SECTORS]
    x = one_way(pd.DataFrame.from_dict(xlm, orient="index").reindex(columns=cols))
    xc = one_way(pd.DataFrame.from_dict(close, orient="index").reindex(columns=cols))
    p0, ind = group_estimate(x, [P0]), group_estimate(x, SECTORS)
    p0_c, ind_c = group_estimate(xc, [P0]), group_estimate(xc, SECTORS)
    sc = scenarios(p0, ind, p0_c, ind_c)
    dirty = "-dirty" if _git("status", "--porcelain") else ""
    prov = {
        "git_hash": _git("rev-parse", "HEAD") + dirty,
        "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "data_snapshot_hash": snap,
    }
    doc = {
        "unit": "one-way half-spread, fraction of the mid price (Costs.half_spread)",
        "window": f"{FIRST}..{LAST}",
        "provenance": prov,
        "scenarios": sc,
        "detail": {"P0": _detail(p0), "IND": _detail(ind),
                   "P0_close": _detail(p0_c), "IND_close": _detail(ind_c)},
        "per_etf_median": {i: float(x[i].median()) for i in cols},
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(doc, sort_keys=False)
    (OUT / "estimate.yaml").write_text(text, encoding="utf-8", newline="\n")
    row = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **prov,
        "phase": "5",
        "hypothesis": "",
        "purpose": "calibration",
        "sample_block": f"{FIRST}..{LAST}",
        "model": "XLM/2",
        "policy": "",
        "scenario": "S1",
        "metric_name": "s_P0|s_IND",
        "metric_value": f"{sc['S1']['P0']:.6g}|{sc['S1']['IND']:.6g}",
        "n_configs_in_family": "1",
        "notes": "half-spread calibration (spreads.md), not a test",
    }
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, list(row)).writerow(row)
    for k, v in sc.items():
        print(k, {g: f"{s / 1e-4:.2f} bp" for g, s in v.items()})


if __name__ == "__main__":
    main()
