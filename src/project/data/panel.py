"""Assemble the R3 monthly panel and the daily EUR file (data_layer.md §4–6).

Run:  python -m project.data.panel   (reads data/raw, writes data/processed and, on first
run only, config/data_snapshot.yaml with the holdout bounds).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from project.data.currency import (
    daily_eur_returns,
    eur_per_usd,
    from_percent,
    monthly_eur_returns,
    monthly_fx,
)
from project.data.holdout import guard, read_holdout, write_snapshot_config
from project.data.parsers import (
    french_section,
    parse_ecb_usd_per_eur,
    parse_fred_json,
    parse_fred_monthly,
    parse_french,
    read_zip_text,
)
from project.data.snapshot import load_manifest, verify
from project.features import industry as ind
from project.features.normalize import impute_with_indicator, rank_normalize

REQUIRED = ("mom", "rev", "vol1")


@dataclass(frozen=True)
class Inputs:
    r_m: pd.DataFrame  # monthly USD decimal returns, PeriodIndex
    r_d: pd.DataFrame  # daily USD decimal returns
    mkt_d: pd.Series  # daily market return (Mkt-RF + RF), decimal
    mkt_m: pd.Series  # monthly market return, decimal
    be_me: pd.DataFrame  # annual sum BE / sum ME
    size: pd.DataFrame  # average firm size (monthly level)
    nfirms: pd.DataFrame  # number of firms (monthly level)
    x: pd.Series  # EUR per USD, daily ECB
    macro: pd.DataFrame  # term, def (percent per year), monthly


def read_fred(path: Path, name: str) -> pd.Series:
    """S5 from the graph CSV (data/raw snapshot) or the API JSON (live vintages, D-013)."""
    text = path.read_text("utf-8")
    return parse_fred_json(text, name) if path.suffix == ".json" else parse_fred_monthly(text)


def load_inputs(raw: Path) -> Inputs:
    entries = load_manifest(raw / "MANIFEST.yaml")
    if problems := verify(raw, entries):
        raise RuntimeError(f"snapshot verification failed: {problems}")
    p = {e.source_id: raw / e.path for e in entries}
    s1 = parse_french(read_zip_text(p["S1_ind49_monthly"]))
    s2 = parse_french(read_zip_text(p["S2_ind49_daily"]))
    ffm = from_percent(french_section(parse_french(read_zip_text(p["S3_ff3_monthly"])), None))
    ffd = from_percent(french_section(parse_french(read_zip_text(p["S3_ff3_daily"])), None))
    fred = {k: read_fred(p[f"S5_fred_{k}"], k) for k in ("GS10", "TB3MS", "BAA", "AAA")}
    return Inputs(
        r_m=from_percent(french_section(s1, "Average Value Weighted Returns -- Monthly")),
        r_d=from_percent(french_section(s2, "Average Value Weighted Returns -- Daily")),
        mkt_d=ffd["Mkt-RF"] + ffd["RF"],
        mkt_m=ffm["Mkt-RF"] + ffm["RF"],
        be_me=french_section(s1, "Sum of BE / Sum of ME"),
        size=french_section(s1, "Average Firm Size"),
        nfirms=french_section(s1, "Number of Firms in Portfolios"),
        x=eur_per_usd(parse_ecb_usd_per_eur(p["S4_ecb_usd_eur"].read_text("utf-8"))),
        macro=pd.DataFrame(
            {"term": fred["GS10"] - fred["TB3MS"], "def": fred["BAA"] - fred["AAA"]}
        ),
    )


def build(inp: Inputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (panel long by (month, industry) over U_t, daily long by (date, asset))."""
    idx = pd.PeriodIndex(inp.r_m.index)
    us_days = pd.DatetimeIndex(inp.r_d.index)
    raw = {
        "mom": ind.momentum(inp.r_m),
        "rev": ind.reversal(inp.r_m),
        "vol1": ind.vol1(inp.r_d).reindex(idx),
        "vol12": ind.vol12(inp.r_d).reindex(idx),
        "beta": ind.beta(inp.r_m, inp.mkt_m),
        "bm": ind.book_to_market(inp.be_me, idx),
        "size": ind.log_lagged(inp.size.reindex(idx)),
        "nfirms": ind.log_lagged(inp.nfirms.reindex(idx)),
    }
    universe = raw["mom"].notna() & raw["rev"].notna() & raw["vol1"].notna()  # U_t (§4)
    wide: dict[str, pd.DataFrame] = dict(raw)
    for k, f in raw.items():
        z, miss = impute_with_indicator(rank_normalize(f, universe), universe)
        wide[f"z_{k}"] = z
        if k not in REQUIRED:
            wide[f"miss_{k}"] = miss
    nxt_usd = inp.r_m.shift(-1)
    nxt_eur = monthly_eur_returns(inp.r_m, monthly_fx(inp.x, us_days)).shift(-1)
    label = nxt_eur.where(nxt_eur.notna(), nxt_usd).where(universe)
    wide |= {
        "r_next_usd": nxt_usd,
        "r_next_eur": nxt_eur,
        "r_next_dm": label.sub(label.mean(axis=1), axis=0),  # demeaned over U_t with a label
        "label_is_eur": nxt_eur.notna().astype(float),
    }
    rows, cols = np.nonzero(universe.to_numpy(dtype=bool))  # cells in U_t, row-major order
    keys = pd.MultiIndex.from_arrays(
        [idx[rows], universe.columns[cols]], names=["month", "industry"]
    )
    panel = pd.DataFrame({k: v.stack(future_stack=True).reindex(keys) for k, v in wide.items()})
    mvol = ind.vol1(inp.mkt_d.to_frame("m"))["m"].rename("mvol")
    macro = inp.macro.join(mvol, how="outer").reindex(idx)
    panel = panel.join(macro, on="month")
    assets = pd.concat([inp.r_d, inp.mkt_d.rename("_MKT")], axis=1)
    daily = pd.DataFrame(
        {
            "r_usd": assets.stack(future_stack=True),
            "r_eur": daily_eur_returns(assets, inp.x).stack(future_stack=True),
        }
    ).rename_axis(["date", "asset"])
    return panel, daily


def load_panel(
    path: Path = Path("data/processed/panel.parquet"),
    cfg: Path = Path("config/data_snapshot.yaml"),
    *,
    allow_holdout: bool = False,
    reason: str | None = None,
) -> pd.DataFrame:
    """The only sanctioned reader: rows touching the holdout are dropped unless logged."""
    df = pd.read_parquet(path)
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    panel = df.set_index(["month", "industry"])
    return guard(panel, read_holdout(cfg), allow=allow_holdout, reason=reason)


def main(
    raw: Path = Path("data/raw"),
    out: Path = Path("data/processed"),
    cfg: Path = Path("config/data_snapshot.yaml"),
) -> None:
    inp = load_inputs(raw)
    m_end = pd.PeriodIndex(inp.r_m.index)[-1]
    if not cfg.exists():
        date = load_manifest(raw / "MANIFEST.yaml")[0].path.split("/")[1]
        write_snapshot_config(cfg, date, m_end, raw / "MANIFEST.yaml")
    panel, daily = build(inp)
    out.mkdir(parents=True, exist_ok=True)
    panel.reset_index().assign(month=lambda d: d["month"].astype(str)).to_parquet(
        out / "panel.parquet"
    )
    daily.reset_index().to_parquet(out / "daily_eur.parquet")
    print(f"panel {panel.shape}  daily {daily.shape}  M_end {m_end}")


if __name__ == "__main__":
    main()
