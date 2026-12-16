"""FRED API parity check (deviation D-013): the API must give the snapshot's S5 values.

Downloads GS10, TB3MS, BAA and AAA through the FRED API (key from FRED_API_KEY) into a
temporary folder and compares them with the graph-CSV files of a committed snapshot over every
month both contain. Acceptance: identical values (|difference| <= 1e-12) and identical missing
months. Prints counts and the largest difference only; the key is never printed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from project.data.panel import read_fred
from project.data.snapshot import load_manifest, snapshot

TOL = 1e-12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path("config/data_sources_live.yaml").read_text("utf-8"))
    cfg["sources"] = [s for s in cfg["sources"] if s["id"].startswith("S5_")]
    old = {e.source_id: a.snapshot / e.path for e in load_manifest(a.snapshot / "MANIFEST.yaml")}
    worst, bad = 0.0, []
    with tempfile.TemporaryDirectory() as tmp:
        conf = Path(tmp) / "s5.yaml"
        conf.write_text(yaml.safe_dump(cfg), "utf-8")
        snapshot(conf, Path(tmp) / "api", "parity")
        new = {e.source_id: Path(tmp) / "api" / e.path
               for e in load_manifest(Path(tmp) / "api" / "MANIFEST.yaml")}  # fmt: skip
        for sid in sorted(new):
            name = sid.removeprefix("S5_fred_")
            x, y = read_fred(old[sid], name), read_fred(new[sid], name)
            common = x.index.intersection(y.index)
            dx, dy = x[common].to_numpy(), y[common].to_numpy()
            same_nan = bool((np.isnan(dx) == np.isnan(dy)).all())
            gap = float(np.nanmax(np.abs(dx - dy))) if len(common) else float("nan")
            worst = max(worst, gap)
            print(f"{name:6s} months compared {len(common)} ({common[0]}..{common[-1]}), "
                  f"max |diff| {gap:.2e}, missing months agree {same_nan}, "
                  f"API last month {y.index[-1]}")  # fmt: skip
            if not (gap <= TOL and same_nan):
                bad.append(name)
    if bad:
        sys.exit(f"FRED API parity FAILED for {bad}")
    print(f"FRED API parity passed (max |diff| {worst:.2e})")


if __name__ == "__main__":
    main()
