# Phase 1: Point-in-time data layer, specification

**Status:** approved on 2026-11-19 (phase protocol steps 1–4)
**Implements:** `RESEARCH_PLAN.md` §3 under design R3 (`docs/preregistration.md` §1–2, frozen as `prereg-v1`).
**Scope:** the primary R3 panel only. The R1 single-stock panel gets its own specification later, since it needs the SEC User-Agent and Tiingo decisions.

---

## 1. Sources and snapshot

| ID | Source | Content | Frequency | Coverage needed |
|---|---|---|---|---|
| S1 | French Data Library, *49 Industry Portfolios* | VW returns with dividends; average firm size; number of firms; sum BE / sum ME (annual) | monthly + annual | 1965-01 → $M_{end}$ |
| S2 | French, *49 Industry Portfolios (daily)* | VW daily returns | daily | 1965 → $M_{end}$ |
| S3 | French, *F-F Research Data Factors* (monthly, daily) | Mkt−RF, RF, so the market return is Mkt−RF + RF | monthly, daily | same |
| S4 | ECB Data Portal, series `EXR.D.USD.EUR.SP00.A` | USD per 1 EUR, reference rate (≈14:15 CET) | daily | 1999-01-04 → $M_{end}$ |
| S5 | FRED: `GS10`, `TB3MS`, `BAA`, `AAA` | 10y and 3m Treasury, Moody's Baa/Aaa yields (monthly averages) | monthly | 1965 → $M_{end}$ |

**Verified facts (2026-11-19).** French's detail page states the 49-industry daily and monthly returns run to **September 2026**. Industry assignment is **point-in-time**: "at the end of June of year t based on its four-digit SIC code at that time (… Compustat SIC codes for the fiscal year ending in calendar year t−1 …)". So industry composition has no look-ahead, and the pre-registration §9 check is **cleared**.

**Snapshot protocol.**
- One download of S1–S5 is made into `data/raw/<source>/<YYYY-MM-DD>/`.
- A manifest `data/raw/MANIFEST.yaml` records the URL, download timestamp, byte size and SHA-256.
- `config/data_snapshot.yaml` records $M_{end}$ and the **holdout bounds** $\mathcal H = [M_{end}-35, M_{end}]$. It is written once and is read-only afterwards.
- All later stages read only from the snapshot, never the network.

## 2. Timing conventions

- **Month $t$** is the calendar month. The **information set at the decision timestamp** $\mathcal F_t$ contains all data dated within month $t$ or earlier, and nothing dated after the last trading day of month $t$.
- The **label** for month $t$ is the month-$(t+1)$ return.
- **Daily data for month $t+1$** are used only by the simulator, to execute orders on plan or execution dates (pre-registration §2; event chronology §7.1). They never enter features dated $t$.

## 3. Currency conversion

Let $S_d$ be USD per EUR on ECB day $d$. The EUR value of 1 USD is $X_d = 1/S_d$, in EUR/USD.

- **Monthly:** $r^{EUR}_{i,t} = (1+r^{USD}_{i,t})\,X_{t}/X_{t-1} - 1$, where $X_t$ is the last ECB fixing **on or before the last US trading day of month $t$**, i.e. the daily $X_d$ below, taken at the month's last US trading day.
  - *Amended 2026-11-19, during batch (d).* The original "last ECB fixing in month $t$" disagreed with compounded daily EUR returns by 47–69 bp in the four months whose 31 May was a US holiday with an ECB fixing (May 1999, 2004, 2010, 2021).
  - With the amended definition, compounded daily and monthly EUR returns telescope exactly, and the decision timestamp (the US close) is respected. On the real data, the FX-handling discrepancy falls to 0.19 bp at the 99th percentile and 4.5 bp at most.
  - Routine numerical choice, user-delegated.
- **Daily:** $r^{EUR}_{i,d} = (1+r^{USD}_{i,d})\,X_{d}/X_{d^-}-1$, where $d^-$ is the previous US trading day. $X$ is forward-filled across days without an ECB fixing (TARGET holidays). Days with an ECB fixing but no US trading carry the FX move into the next US trading day.

**Approximation (timing mismatch).** ECB fixes at about 14:15 CET, while US closes are at 16:00 ET, about 7.75 hours later. Converting a US close with the same day's ECB fix misprices the FX move over those hours.
- *Validity:* the error is mean-zero noise with a standard deviation of roughly $\sigma_{FX}\sqrt{7.75/24}$ per day.
- It is negligible at monthly frequency for the CE estimand. Its effect on daily realized volatility is small but non-zero.
- Diagnostic: compare monthly compounded daily EUR returns with the monthly formula.

**Units check.** $r$ is dimensionless; $X$ is EUR/USD; $X_t/X_{t-1}$ is dimensionless ✔.

**Lemma A (feature currency).** Rank-normalized features built from **gross-return products**, such as momentum, are identical in USD and EUR, because $1+mom^{EUR}_i = (1+mom^{USD}_i)\cdot k_t$ with $k_t>0$ common to all $i$. Volatility and beta are **not** invariant, because FX volatility adds a common but non-multiplicative term.
- *Decision (routine, documented):* all features are computed from **USD** returns, for consistency across the pre-1999 and post-1999 samples.
- Targets and evaluation use EUR (pre-registration §1.2).
- *Proof of the invariance:* $\prod_s(1+r^{USD}_{i,s})X_s/X_{s-1} = (X_{t-1}/X_{t-12})\prod_s(1+r^{USD}_{i,s})$, and ranks are invariant to a common positive factor. ∎

## 4. Universe

$\mathcal U_t$ = industries with all **required** features at $t$ (momentum, reversal, vol1). This is the **decision universe**, over which ranks are taken, and it is $\mathcal F_t$-measurable. Rows whose label $r_{i,t+1}$ is missing are dropped only from estimation and evaluation, never from the ranking.
- *Amended 2026-11-19, batch e2.* The original definition also required a non-missing month-$(t+1)$ return, which is a future fact, i.e., a look-ahead in the cross-section being ranked.
- No industry return is missing after 1969-07, so the change does not alter any value in the sample, but the definition is now correct. French codes missing values as −99.99 / −999 and these map to NaN. Some industries (e.g., Gold, Hlth) start later in the 1960s, so $N_t$ can be below 49 early in the sample. The **observed $N_t$ path is reported**.

**Survivorship.** The portfolios are built by French from CRSP, including delisted firms and their delisting returns. R3 is therefore free of survivorship bias at the asset level by construction (data audit §1, #5). The survivorship-bias quantification required by plan §3 applies to R1 and is deferred to R1's specification.

## 5. Characteristics (all from USD data, all dated $t$)

| Feature | Definition | Window / availability | Required? |
|---|---|---|---|
| `mom` | $\prod_{s=t-11}^{t-1}(1+r_{i,s})-1$ (skips month $t$) | 11 monthly returns | yes |
| `rev` | $r_{i,t}$ | — | yes |
| `vol1` | $\sqrt{\sum_{d\in t} r_{i,d}^2}$ (realized; not annualized) | ≥ 15 trading days | yes |
| `vol12` | $\sqrt{\frac{21}{n}\sum_{d\in[t-11,t]} r_{i,d}^2}$, scaled to a monthly unit | ≥ 200 trading days | no |
| `beta` | OLS slope of $r_{i,s}$ on $r_{m,s}$, $s\in[t-59,t]$, via `lstsq` (no explicit inverse) | ≥ 36 months | no |
| `bm` | $\text{sum BE}/\text{sum ME}$ (raw ratio, **amended 2026-11-19**, was $\ln$) from French's annual table for formation year $y$, used for months **July $y$ → June $y+1$** | pre-registered availability assumption | no |

*Amendment to `bm` (2026-11-19, batch e1, user-delegated).* French's Smoke industry has had negative aggregate book equity since about 2015 (BE/ME ≈ −0.02 to −0.07). $\ln$ is undefined there and would have imputed 99 months to the median rank. Rank normalization is invariant to the monotone $\ln$ on positive values, so using the raw ratio changes no other rank. It keeps negative book equity as the lowest-ranked (most extreme low-B/M) value, which is economically meaningful.
| `size` | $\ln(\text{average firm size})$ from French's monthly table, **lagged one month** | lag (routine, conservative) | no |
| `nfirms` | $\ln(\text{number of firms})$, lagged one month | — | no |

**Rank normalization (cross-sectional, month $t$ only).**
- $z_{k,i,t} = 2\,\frac{\mathrm{rank}_{t}(x_{k,i,t})-1}{N^{k}_t-1}-1 \in[-1,1]$, with average ranks for ties. $N^k_t$ is the number of non-missing values of feature $k$.
- If a non-required feature is missing, it is set to $0$ (the cross-sectional median rank), and an indicator `miss_k` is added.
- **Modeling assumption:** this imputation is uninformative about the label. A Phase 3 check compares IC with and without imputed observations.

**Macro (monthly averages, known by the end of month $t$):**
- `term` = GS10 − TB3MS
- `def` = BAA − AAA
- `mvol` = realized monthly market volatility from daily S3 data

These market-rate series are not revised, so ALFRED vintages are not needed. That claim gets a check against ALFRED at implementation.

**Labels.**
- $r^{EUR}_{i,t+1}$ is defined for $t+1 \ge$ 1999-02.
- $\tilde r_{i,t+1} = r_{i,t+1}-\frac1{N_t}\sum_{j\in\mathcal U_t} r_{j,t+1}$, in EUR when defined and USD before. This is justified by the pre-registration lemma.
- The label currency is stored as a column.

## 6. Deliverables and schema

**`data/processed/panel.parquet`**, one row per (month $t$, industry $i\in\mathcal U_t$):
- keys: `month` (period), `industry` (French code)
- raw features: `mom, rev, vol1, vol12, beta, bm, size, nfirms`
- normalized features: `z_*`, plus `miss_*`
- macro: `term, def, mvol`
- labels: `r_next_usd`, `r_next_eur` (nullable), `r_next_dm` (demeaned), `label_ccy`
- flag: `in_holdout` (label month in $\mathcal H$)

**`data/processed/daily_eur.parquet`:** daily USD and EUR returns, plus FX, for the simulator.

**Other deliverables:** `docs/data_dictionary.md` (each column: definition, unit, source, availability lag) and `docs/bias_report.md` (§4: survivorship statement, $N_t$ path, missing-data rates, FX-timing diagnostic).

## 7. Validation protocol and acceptance tests

1. **No-future-data test (the core anti-leakage test).** For every month $t$, rebuild all features from inputs truncated to dates $\le$ end of $t$, and assert equality with the panel. This is a direct test of $\mathcal F_t$-measurability, not a date-column heuristic. For `bm`, the truncation uses the July-$y$ availability rule.
2. **Holdout lock.** The panel loader raises an error for any request touching `in_holdout` rows unless called with an explicit flag, and every flagged call is logged. Tested.
3. **Unit tests per formula:**
   - momentum on a hand series
   - realized vol on a hand series
   - beta compared with a closed form on a synthetic exact-linear series
   - the EUR conversion identity
   - monthly compounding of daily EUR returns vs. the monthly formula, within a tolerance justified by the FX-timing approximation
4. **Property tests (hypothesis):**
   - Lemma A invariance: ranks of momentum under a random common FX path
   - $z\in[-1,1]$, with the mean of $z$ equal to 0 when nothing is missing
   - the demeaned label sums to 0 within each month
5. **External cross-checks:**
   - French's monthly market return vs. compounded daily (S3)
   - industry monthly vs. compounded daily (S1 vs. S2). The tolerance is documented: French's monthly and daily series are built separately, so small differences are expected.
6. **Missing-code handling:** a test that −99.99 and −999 never survive into numeric columns.

## 8. Decisions requested

1. Approve this specification. In particular:
   - features computed in USD (Lemma A)
   - the one-month lag on `size` and `nfirms`
   - median imputation plus missing indicators
   - the required-feature set defining $\mathcal U_t$
2. Permission, at implementation time, to download S1–S5. These are all public, with no account needed, and are a few MB each; exact sizes will be stated when asking.
3. Implementation then proceeds in reviewable batches of about 150 lines or fewer, each with its own tests:
   - (a) project scaffold (`uv`, ruff, mypy, pytest, pre-commit)
   - (b) download and snapshot manifest
   - (c) parsers for French and ECB
   - (d) FX conversion
   - (e) features
   - (f) panel assembly and holdout lock
   - (g) the no-future-data test
   - (h) reports
