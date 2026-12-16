"""6(h4h) holdout script: windows, the Phase 3 reproduction check, Layer A, targets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase5"))
import holdout_h as hh  # type: ignore[import-not-found]
import precompute_targets as pt  # type: ignore[import-not-found]

from project.models.adapters import TARGET


def test_holdout_window_is_the_snapshot_holdout() -> None:
    months, origins, years = hh.window("H")
    assert (str(months[0]), str(months[-1]), len(months)) == ("2023-10", "2026-09", 36)
    assert (str(origins[0]), str(origins[-1])) == ("2023-09", "2026-08")
    assert years == [2023, 2024, 2025, 2026]
    sm, _, sy = hh.window("smoke")
    assert str(sm[-1]) == "2023-09" and len(sm) == 36 and sy == [2020, 2021, 2022, 2023]


def _fc(months: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [pd.PeriodIndex(months, freq="M"), [f"I{k}" for k in range(8)]],
        names=["month", "industry"],
    )
    df = pd.DataFrame({m: rng.normal(0, 0.01, len(idx)) for m in hh.FC_MODELS}, index=idx)
    df["M0_zero"] = 0.0
    df[TARGET] = df["M5_lgbm"] + rng.normal(0, 0.01, len(idx))
    return df


def test_check_overlap_counts_equal_rows_and_refuses_any_gap() -> None:
    new = _fc(["2023-07", "2023-08", "2023-09"])
    committed = new.loc[new.index.get_level_values("month") < pd.Period("2023-09", "M")]
    committed = committed.reset_index().assign(month=lambda d: d["month"].astype(str))
    assert hh.check_overlap(new, committed) == 16
    bad = committed.copy()
    bad["M5_lgbm"] = bad["M5_lgbm"] + np.where(bad.index == 3, 1e-8, 0.0)
    with pytest.raises(ValueError, match="M5_lgbm differs"):
        hh.check_overlap(new, bad)
    with pytest.raises(ValueError, match="no forecast row overlaps"):
        hh.check_overlap(_fc(["2024-01"]), committed)


def test_layer_a_on_planted_signal() -> None:
    fc = _fc([str(p) for p in pd.period_range("2020-01", "2022-12", freq="M")])
    a = hh.layer_a(fc)
    assert a["months"] == 36 and a["rows"] == 36 * 8
    assert a["M5_lgbm"]["mean_ic"] > 0.4 and a["M5_lgbm"]["r2_vs_M0"] > 0.3
    assert a["M3_ridge"]["r2_vs_M0"] < 0  # noise forecast does worse than zero
    assert a["dm_M3_vs_M5"]["t"] > 3
    fc[TARGET] = fc[TARGET].where(np.arange(len(fc)) > 0)
    with pytest.raises(ValueError, match="label"):
        hh.layer_a(fc)


@pytest.mark.skipif(not Path("data/processed/daily_eur.parquet").exists(), reason="no data")
def test_compute_targets_reproduces_committed_targets() -> None:
    from project.data.holdout import guard_daily, read_holdout

    fc = pd.read_parquet("experiments/phase3/forecasts.parquet")
    fc["month"] = pd.PeriodIndex(fc["month"], freq="M")
    some = fc[fc["month"].astype(str).isin(["2002-05", "2016-03", "2023-08"])]
    df = guard_daily(
        pd.read_parquet("data/processed/daily_eur.parquet").set_index("date"),
        read_holdout(Path("config/data_snapshot.yaml")),
    ).reset_index()
    new = pt.compute_targets(some, df)
    old = pd.read_parquet("experiments/phase5/targets.parquet")
    keys = ["origin", "model", "gamma", "industry"]
    m = new.merge(old, on=keys, suffixes=("", "_old"), validate="one_to_one")
    assert len(m) == len(new) == 3 * 2 * 4 * 49
    assert (m["sigma"] == m["sigma_old"]).all()
    assert np.max(np.abs(m["w"] - m["w_old"])) < 1e-12


def test_log_rows_write_layer_a_and_c_before_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "log.csv"
    monkeypatch.setattr(hh, "LOG", log)
    ic = {"mean_ic": 0.01, "t": 0.5, "p_two_sided": 0.6, "r2_vs_M0": -0.01}
    a = {"M5_lgbm": ic, "M3_ridge": ic, "dm_M3_vs_M5": {"mean": 0.0, "t": 0.1, "p_one_sided": 0.4}}
    met = {"wealth": 1.0, "paid": 1.0, "twr": 0.1, "mwr": 0.1, "mdd": -0.1}
    cost = {"fees": 1.0, "spread": 0.1, "taxes": 0.0}
    v = {"metrics": [met] * 10, "costs": [cost] * 10, "tc": [{"cap": 0, "mv": 0, "cap_target": 0}]}
    prim = {p: v for p in ["P0", "P1", "P2", "P3", "P4"]}
    prov = {"git_hash": "h", "freeze_sha256": "f", "data_snapshot_hash": "d"}
    hh.log_rows(a, prim, prov)
    rows = pd.read_csv(log, header=None)
    assert len(rows) == 3 + 5 * 3 + 4  # Layer A; W_T, costs, TWR per policy; TC for P1-P4
    assert set(rows[7]) == {"holdout"} and set(rows[8]) == {"H:2023-10..2026-09"}
    w_t = rows.loc[rows[12] == "W_T|paid", 13]
    assert len(w_t) == 5 and all(x.split("|")[0].count(";") == 9 for x in w_t)  # one per C0
