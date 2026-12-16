"""Data feasibility gate (RESEARCH_PLAN §0.5): free-data coverage probe for S&P 500 exits.

Measures, for every ticker that was ever an S&P 500 member in a free point-in-time
membership file, whether a free price source lists a price history covering the
ticker's membership span. Writes nothing; prints a summary.

This is an audit diagnostic, not part of the research pipeline. Matching is by
ticker only. That is a known weakness: renames (e.g. ABC -> COR) produce false
"not found", and reused tickers can produce false "found". The figures are
therefore indicative, not exact bounds (see docs/data_audit.md §3).

Inputs (downloaded manually; versions recorded in docs/data_audit.md):
  --members  hanshof/sp500_constituents: sp_500_historical_components.csv
             columns: date, tickers (comma-separated list of members on that date)
  --prices   Tiingo supported_tickers.csv
             columns: ticker, exchange, assetType, priceCurrency, startDate, endDate
"""

from __future__ import annotations

import argparse

import pandas as pd

US_EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS", "PINK", "OTC"}
SLACK = pd.Timedelta(days=31)  # tolerance for month-level alignment of start/end dates


def membership_spans(members_csv: str) -> pd.DataFrame:
    """Return first/last membership date per ticker and whether the ticker has exited."""
    snaps = pd.read_csv(members_csv, parse_dates=["date"])
    long = snaps.assign(ticker=snaps["tickers"].str.split(",")).explode("ticker")
    long["ticker"] = long["ticker"].str.replace(".", "-", regex=False).str.upper()
    span = long.groupby("ticker")["date"].agg(first="min", last="max")
    span["exited"] = span["last"] < snaps["date"].max()
    return span


def price_spans(prices_csv: str) -> pd.DataFrame:
    """Return the earliest start and latest end date per US stock ticker."""
    p = pd.read_csv(prices_csv, parse_dates=["startDate", "endDate"])
    p = p[p["exchange"].isin(US_EXCHANGES) & (p["assetType"] == "Stock")]
    p = p.assign(ticker=p["ticker"].str.upper())
    return p.groupby("ticker").agg(start=("startDate", "min"), end=("endDate", "max"))


def coverage(span: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Flag `found` (ticker listed) and `covers` (price span covers membership span ± SLACK)."""
    j = span.join(prices, how="left")
    j["found"] = j["start"].notna()
    j["covers"] = j["found"] & (j["start"] <= j["first"] + SLACK) & (j["end"] >= j["last"] - SLACK)
    return j


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--members", required=True)
    ap.add_argument("--prices", required=True)
    args = ap.parse_args()

    j = coverage(membership_spans(args.members), price_spans(args.prices))

    def summary(d: pd.DataFrame) -> str:
        return f"n={len(d):5d} found={d['found'].mean():.1%} covers={d['covers'].mean():.1%}"

    for name, d in [("all", j), ("exited", j[j["exited"]]), ("current", j[~j["exited"]])]:
        print(f"{name:8s} {summary(d)}")
    ex = j[j["exited"]]
    for y0, y1 in [(1996, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2026)]:
        print(f"  exited {y0}-{y1}: {summary(ex[ex['last'].dt.year.between(y0, y1)])}")


if __name__ == "__main__":
    main()
