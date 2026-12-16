# Data dictionary (Phase 1, design R3)

**Built by:** `python -m project.data.panel`, from the snapshot of 2026-11-19 (`data/raw/MANIFEST.yaml`; `config/data_snapshot.yaml`).
**Read only through:** `project.data.panel.load_panel`, which drops holdout rows unless access is logged.
**Specification:** `docs/math/data_layer.md`.

Timing convention: a row dated month $t$ uses information up to the end of month $t$ (tested in `tests/data/test_pit.py`). Labels refer to month $t+1$.

## `data/processed/panel.parquet`

One row per (month $t$, industry $i \in \mathcal U_t$). $\mathcal U_t$ = industries with `mom`, `rev` and `vol1` non-missing at $t$.

| Column | Definition | Unit | Source | Availability |
|---|---|---|---|---|
| `month` | feature month $t$ | YYYY-MM | — | — |
| `industry` | French 49-industry code (e.g., `Agric`) | — | S1 | point-in-time SIC assignment by French |
| `mom` | $\prod_{s=t-11}^{t-1}(1+r_{i,s})-1$ | decimal, USD | S1 VW monthly | end of $t$ |
| `rev` | $r_{i,t}$ | decimal, USD | S1 | end of $t$ |
| `vol1` | $\sqrt{\sum_{d\in t} r_{i,d}^2}$ (≥ 15 days) | decimal per month | S2 VW daily | end of $t$ |
| `vol12` | $\sqrt{(21/n)\sum r_{i,d}^2}$ over months $t-11..t$ (≥ 200 days) | decimal per month | S2 | end of $t$ |
| `beta` | 60-month OLS slope on the market (≥ 36 obs) | — | S1, S3 | end of $t$ |
| `bm` | sum BE / sum ME of formation year $y$, for July $y$ → June $y+1$ (raw ratio, may be negative) | ratio | S1 annual | July rule |
| `size` | log average firm size, lagged 1 month | log $ millions | S1 | $t-1$ value |
| `nfirms` | log number of firms, lagged 1 month (0 → missing) | log count | S1 | $t-1$ value |
| `z_<f>` | cross-sectional rank of `<f>` within $\mathcal U_t$, scaled to $[-1,1]$; missing → 0 | — | derived | month-$t$ cross-section |
| `miss_<f>` | 1 if `<f>` was missing and imputed (not for `mom`, `rev`, `vol1`) | 0/1 | derived | — |
| `r_next_usd` | $r^{USD}_{i,t+1}$ | decimal | S1 | **label** |
| `r_next_eur` | $(1+r^{USD}_{i,t+1})X_{t+1}/X_t - 1$; $X_t$ = EUR per USD at the last US trading day of $t$ | decimal | S1, S4 | **label**; label months from 1999-02 |
| `r_next_dm` | label (EUR if available, else USD) minus its mean over $\mathcal U_t$ | decimal | derived | **training target** |
| `label_is_eur` | 1 if `r_next_dm` is built from EUR | 0/1 | — | — |
| `term` | GS10 − TB3MS (monthly averages) | % per year | S5 FRED | end of $t$ |
| `def` | BAA − AAA (monthly averages) | % per year | S5 FRED | end of $t$ |
| `mvol` | realized monthly market volatility from daily (Mkt-RF + RF) | decimal per month | S3 daily | end of $t$ |

## `data/processed/daily_eur.parquet`

One row per (US trading day, asset). Assets are the 49 industries plus `_MKT` (the French market, Mkt-RF + RF). Rows dated on or after 2023-10-01 are the holdout and are dropped by `holdout.guard_daily` unless access is logged.

| Column | Definition | Unit |
|---|---|---|
| `date`, `asset` | US trading day; industry code or `_MKT` | — |
| `r_usd` | French daily VW return | decimal |
| `r_eur` | $(1+r_{usd})X_d/X_{d^-}-1$, where $X_d$ is the last ECB fixing on or before $d$ (NaN before 1999-01-05) | decimal |

## Sources (`config/data_sources.yaml`)

| ID | Content |
|---|---|
| S1 | French, 49 Industry Portfolios (monthly; annual BE/ME; firm counts; firm size) |
| S2 | French, 49 Industry Portfolios, daily |
| S3 | French, F-F Research Data Factors (monthly, daily) |
| S4 | ECB `EXR.D.USD.EUR.SP00.A` (USD per 1 EUR) |
| S5 | FRED GS10, TB3MS, BAA, AAA |

Notes:
- French returns are published in percent and converted to decimals in `project.data.currency.from_percent`.
- French's risk-free rate comes from Ibbotson until May 2024 and from another source afterwards (stated in S3). It enters only `_MKT`.
