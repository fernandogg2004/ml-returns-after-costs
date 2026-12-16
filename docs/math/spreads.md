# Half-spread calibration (simulator input $s$)

> Status: **approved 2026-11-20**. It replaces the Corwin–Schultz proposal in `simulator.md` §8(ii) (deviation D-006).
> Implementation in batches (§6).

## 1. Estimand

$s_g$ is the **expected proportional one-way execution cost** of a small retail market order (under about €50k) in an ETF of group $g$, executed at the close. It is used in the simulator as a buy at $P(1+s)$ and a sell at $P(1-s)$ (`simulator.md` §2). There are two groups:
- $g=\text{P0}$: the S&P 500 UCITS ETF used by the P0 policy (iShares Core S&P 500 UCITS ETF USD (Acc), ISIN IE00B5BMR087, the same fund as the P0 TER entry in `frictions.yaml`).
- $g=\text{IND}$: the 49 hypothetical industry ETFs. One common value is used, as for the TER (a *modeling assumption*). It is calibrated on the **10** real iShares S&P 500 sector UCITS ETFs listed in the Xetra statistics (ISINs in §2). *Correction, 2026-11-20, batch (a):* the approved draft said 11, but the files list no S&P 500 Real Estate sector fund.

This is a **calibration**, not a hypothesis test. Nothing is inferred about $s$, so nothing enters `experiments/log.csv` as a test. The value then serves as a fixed friction parameter, with scenarios around it.

## 2. Data

- **Source:** Deutsche Börse, monthly "ETF & ETP Statistic" workbooks: cashmarket.deutsche-boerse.com → Data & Tech → Statistics → ETF & ETPs. They are free and official.
- **Window:** 36 files, **2020-10 to 2023-09**, all before the holdout (approved 2026-11-20). Files from 2023-10 on are not used for the primary value.
- **Per-ETF field:** "Xetra Liquidity Measure (XLM)" for a €100,000 order, in bp, as the monthly value of month $m$.
- **ISINs:** P0 IE00B5BMR087. Sectors: IE00BDDRF478 (Communication), IE00B4MCHD36 (Consumer Discretionary), IE00B40B8R38 (Consumer Staples), IE00B42NKQ00 (Energy), IE00B4JNQZ49 (Financials), IE00B43HR379 (Health Care), IE00B4LN9N13 (Industrials), IE00B3WJKG14 (Information Technology), IE00B4MKCJ84 (Materials), IE00B4KBBD01 (Utilities). Found by name search in the files.
- **Also used:** the "iXLM" sheet, which gives the same measure for each half-hour from 09:00 to 17:30.
- **Gaps (observed):**
  - 2021-09, 2021-10 and 2021-11 have no XLM column, which leaves 33 usable months.
  - Those three months also have no intraday sheet. Every other file has one, named "iXLM" (2020-10 to 2021-08) or "iXLM ETF" (from 2021-12), with the same half-hour columns (checked in batch (a); the draft wrongly said the 2020-10 to 2020-12 files lacked it).
  - Some funds have two EUR listings under one ISIN (different tickers). Identical lines are merged; an ISIN whose lines disagree is dropped as ambiguous. No target ISIN is affected.
  - Sheet names and columns change across 4 layouts, so the parser finds them by header text, never by fixed position.

**Definition (Deutsche Börse; Gomber & Schweickert 2002; Gomber, Schweickert & Theissen 2015, *Eur. Financial Management*).** For an order book snapshot with mid $M$, let $\bar P^{a}(V)$ and $\bar P^{b}(V)$ be the volume-weighted average prices of a market buy and a market sell of value $V$, obtained by walking the book. Then
$$XLM(V) = \underbrace{10^4\,\frac{\bar P^a(V)-M}{M}}_{XLM_A(V)} + \underbrace{10^4\,\frac{M-\bar P^b(V)}{M}}_{XLM_B(V)}\quad\text{[bp, round trip]}.$$
The monthly figure is an average over snapshots in the month.
- **Not verified:** the sampling frequency, and how Deutsche Börse handles snapshots in which depth cannot fill $V$. Both are listed as open points. The bound in §3 holds only for snapshots that are fully fillable.

## 3. Derivation

**Proposition 1 (monotonicity in order size).** Fix one snapshot whose ask side can fill $V$. Then for every $0<v\le V$:
$$\tfrac{1}{2}\,\text{quoted spread} \;\le\; XLM_A(v) \;\le\; XLM_A(V),$$
and likewise on the bid side.

*Proof.* Let $p(x)$ be the price of the marginal unit when the cumulative buy value is $x$. It is non-decreasing (price priority) and $p(0^+)$ is the best ask. Buying value $v$ purchases $u(v)=\int_0^v dx/p(x)$ units, so $\bar P^a(v)=v/u(v)$, the **harmonic mean** of $p$ over $[0,v]$. Since $1/p$ is non-increasing, its running mean $u(v)/v$ is non-increasing in $v$, so $\bar P^a(v)$ is non-decreasing. Also $\bar P^a(v)\ge p(0^+)$. Subtracting $M$ and dividing by $M>0$ preserves order, and $10^4(p(0^+)-M)/M$ is the quoted half-spread in bp (symmetric quotes around $M$). The bid side is the mirror case. ∎

**Approximation 1.** Our orders are €1 to a few €k, well below €100k, so
$$\hat s_g^{\text{upper}} = \tfrac12\,XLM(10^5)$$
is a **conservative (upward-biased) estimate of the half-spread** on Xetra.
- It is exact only if the best level alone covers €100k.
- In general, Proposition 1 holds snapshot by snapshot, and the monthly average preserves it.
- The quoted half-spread is not published, so the size of the bias is unknown. This is why $s=0$ is kept as a scenario (§4).

**Modeling assumption M1 (venue).**
- TR quotes are its own or a trading partner's, "derived from reference markets" (TR execution policy, quoted in `frictions.yaml`). TR does not execute on Xetra's book.
- We assume TR's effective half-spread equals the Xetra one. Their difference is not identified from free data, so it is handled with scenarios, not estimated.

**Modeling assumption M2 (timing).**
- The simulator executes at the close. The daily-average XLM ignores intraday patterns.
- The iXLM bin for 17:00–17:30 is used as a timing sensitivity check.

## 4. Estimator and scenarios

For ETF $j$ and month $m$, let $x_{jm}=XLM_{jm}/2$ (bp, one-way).
- **Per-ETF level:** $\tilde x_j=\operatorname{median}_m x_{jm}$, the median over usable months. The median is robust to a few stressed months; the plan has no preference.
- **P0:** $\hat s_{P0}=\tilde x_{\text{IE00B5BMR087}}$.
- **IND:** $\hat s_{IND}=\operatorname{median}_{j\in\text{10 sectors}}\tilde x_j$, the median over the 10 sector ETFs.
- **Spread of the estimate (descriptive, not inferential):** for each group, the interquartile range over months, and for IND also over ETFs. The 10 sectors share common market shocks, so their dispersion is not 10 independent observations.

| Scenario | $s_{P0}$ | $s_{IND}$ | Role |
|---|---|---|---|
| S0 | 0 | 0 | lower bound (Proposition 1 makes $\hat s$ an upper bound) |
| **S1 (primary)** | $\hat s_{P0}$ | $\hat s_{IND}$ | headline |
| S2 | $2\hat s_{P0}$ | $2\hat s_{IND}$ | venue-mismatch stress (M1) |
| S3 | iXLM 17:00–17:30 analogue of S1 | same | close timing (M2) |

- **Disclosure:** while checking that the files contain the needed ETFs, I saw per-ETF medians over the 33 months.
  - Round-trip XLM: about 3.7 bp for P0, and 11–24 bp across sectors, which is about 1.9 bp and 5–12 bp one-way.
  - The estimator above (median of medians, factor 1/2, S0–S3) is the one I would have proposed regardless. No alternative was tried.

## 5. Validation and acceptance tests

1. **Parser unit tests**, using small synthetic xlsx files built inside the test, with no network access:
   - all 4 layouts
   - columns found by header text
   - missing XLM column gives NaN, not an error
   - matching by ISIN, since tickers are absent in old layouts
2. **Hand checks:** three cells read by eye from the real files (one per layout) must match the parsed values exactly.
3. **Proposition 1 check on the data:** across bins and months, check that $x_{jm}\ge 0$ and that the iXLM bins are finite and positive. A negative value fails the gate.
4. **Coverage gate:** P0 and each of the 10 sectors need at least 24 usable months, otherwise stop and report.
5. **Reproducibility:**
   - the 36 files' URLs, sizes and SHA-256 hashes are recorded in a separate `config/spread_snapshot.yaml`, verified on every run. *Changed in batch (b):* the draft named `data_snapshot.yaml` and `data_sources.yaml`, but the first holds the frozen holdout bounds and the second drives the R3 panel downloader, so neither is edited.
   - the result goes to `frictions.yaml` (`spread`), with the source URL, "verified on" date, the scenarios and a pointer to this document

## 6. Implementation plan (after approval)

- **(a) Parser** `src/project/data/xlm.py` plus tests (≤ 150 lines).
  - **Reader choice:** standard-library `zipfile` + XML (no new dependency), or adding `openpyxl`.
  - **Proposal:** standard library. The workbooks are plain sheets, which keeps the dependency set unchanged.
- **(b) Script** `scripts/frictions/estimate_spread.py`: computes S1–S3, writes `frictions.yaml` and a short result note, and records the hashes.

## 7. Open points (to verify, not assumed)

- XLM snapshot frequency, and the treatment of insufficient depth: from Deutsche Börse's methodology article *The Market Impact – Liquidity Measure in Electronic Securities Trading*.
- *Resolved (batch (a)):* the 2020-10 to 2021-08 "iXLM" sheet has the same layout. Its footnote says iXLM is computed "only where enough data points were available", which bears on the depth question above but does not answer it for the monthly XLM.
