"""6(h4e) R0 path distribution: rebuilt paths are R0's; the summary (diagnostics.md §5.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import r0_paths_e as rp  # type: ignore[import-not-found]
from confirmatory_e import seed_jobs  # type: ignore[import-not-found]

from project.evaluation.harness import index_paths


def test_rebuilt_paths_are_the_harness_point_estimate_paths() -> None:
    """Child 0 of the secondary root seed, drawn as harness._replicate draws it."""
    seed = int(yaml.safe_load(rp.CONFIG.read_text("utf-8"))["seed"])
    kid, outer, m0 = seed_jobs(seed, 3, 7, 5)[0]
    ref = index_paths(np.random.default_rng(kid), 141, 2.0, m0, 120, outer)
    np.testing.assert_array_equal(rp.r0_paths(141, 2.0, 5, 120), ref)


def test_summary_mean_and_quantiles_by_c0() -> None:
    rows = [{"j": j, "policy": p, "c0": c, **{t: float(j + c) for t in rp.TERMS},
             "tc_cap": np.nan if p == "P0" else j / 10}
            for p in ("P0", "P2") for c in (100.0, 1000.0) for j in range(11)]  # fmt: skip
    s = rp.summarize(pd.DataFrame(rows))
    assert s["P2"]["fees"]["mean"] == [105.0, 1005.0]
    assert s["P2"]["fees"][0.9] == [109.0, 1009.0]
    assert "tc_cap" not in s["P0"] and s["P2"]["tc_cap"][0.5] == [0.5, 0.5]
