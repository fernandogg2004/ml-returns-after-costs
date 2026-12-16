# Data feasibility gate (Step 0.5)

**Status:** approved: design **R3** chosen on 2026-11-19 (deviation D-002) · **Audited:** 2026-11-19 · Constraint: **free data sources only** (decided 2026-11-19)

**Verdict, in one line:** the plan's full design (a survivorship-bias-aware, point-in-time, single-stock panel, US or Europe, over a long sample) **fails the gate on free data**. Two reduced designs pass; see §5. A decision is needed before the pre-registration.

---

## 1. Requirement-by-requirement audit

Verdicts: ✅ pass · ⚠️ pass under a stated assumption or for a reduced period · ❌ fail.

| # | Requirement (plan §0.5) | Free source(s) checked | Finding | Verdict |
|---|---|---|---|---|
| 1 | Historical constituents (US) | hanshof/sp500_constituents (MIT, built from Wikipedia); Wikipedia change log | 3,482 snapshots, 1996-01-02 to **2025-08-23 (stale)**. **Median 467 members per snapshot vs. about 503 true.** Gaps between snapshots reach 88 days. | ❌ as-is; ⚠️ if rebuilt and cross-checked for 2015+ |
| 2 | Total returns including **delisting returns** (US) | Yahoo/yfinance; Stooq; Tiingo public ticker list | **Yahoo: 0 of 8** delisted test tickers return any data. **Stooq:** JavaScript bot-check, so no automated access (and bypassing it is not an option). **Tiingo:** coverage of S&P 500 exits is poor before 2015 (§3). It needs a free account under personal-use terms. Free sources carry no explicit delisting returns. | ❌ before 2015; ⚠️ 2015+ |
| 3 | Filing-date-aligned fundamentals | SEC EDGAR XBRL (companyfacts API, Financial Statement Data Sets) | Free, with filing dates. XBRL tagging begins in **2009** (phased in by filer size, so small filers start later). The SEC requires a declared User-Agent; see §6. | ✅ US 2010+ · ❌ before 2009 |
| 3b | Fundamentals (Europe) | ESEF via filings.xbrl.org | Starts with FY2020/21 reports. XBRL International states coverage is **not comprehensive**. | ❌ |
| 4 | ECB FX rates | ECB euro reference rates | Free, daily, from **1999-01-04**. Earlier EUR conversion needs a synthetic-euro assumption. | ✅ 1999+ |
| 5 | Kenneth French factors and portfolios | French Data Library | Free; CRSP-based, so **survivorship-free, delisting returns included**. Monthly from 1926 (US). | ✅ |
| 6 | FRED and ECB macro series | FRED, ECB Data Portal | Free. Point-in-time **vintages** exist only via ALFRED, for some series. | ✅ (⚠️ use real-time vintages where revisions matter) |
| 7 | Earnings dates | EDGAR 8-K Item 2.02 (results of operations) | Free filing timestamps, since Aug 2004, for domestic filers. Foreign issuers file 6-K instead. | ✅ US 2005+ |
| 8 | Broker / savings-plan **tradability history** | — | TR changes eligibility at will (Client Agreement App. 6 §IV.3) and publishes **no history**. | ❌ not reconstructible, so it must be a stated assumption |
| 9 | Spread (approved: estimate from external quotes) | No free historical quote data | Low-frequency estimators from daily OHLC are free-data compatible: Corwin & Schultz (2012, *JF*) high–low; Abdi & Ranaldo (2017, *RFS*) [M]. | ⚠️ the estimator is an approximation; validate on simulated data |
| 10 | P0 benchmark (UCITS world / S&P 500 ETF) | Live ETFs (no survivorship issue for the benchmark itself) | Large UCITS world ETFs exist from about 2009–2010. Before that, an index proxy is needed (MSCI index data has licensing limits). | ⚠️ |

## 2. Why the single-stock design fails

The binding constraint is **#2 combined with #1**. A point-in-time S&P 500 panel needs prices for every name **while it was a member**, plus its delisting return when it left by merger or bankruptcy. Survivorship bias in free data is concentrated exactly in the names that left, and those are the ones free sources lack. Shumway (1997) shows that omitted delisting returns bias returns *upward*. For our question, that would overstate active-policy value, i.e., bias toward a positive Δ(C). That is not a tolerable direction of error.

## 3. Measured coverage (reproducible)

Script: `scripts/data_audit/coverage_probe.py`. Inputs were downloaded 2026-11-19:

| File | SHA-256 |
|---|---|
| `sp_500_historical_components.csv` (hanshof, MIT) | `02f37a12c11f82218fce422ecf7d95fae1074bd96e664c262a5ea42c120d5fe9` |
| `supported_tickers.csv` (Tiingo public list) | `49fc95db66c7a3e0a36a428fb0f564176e38e8516f7157da982053a5d5affc02` |

| Group | n tickers | Listed in Tiingo | Price span covers membership span |
|---|---:|---:|---:|
| Current members | 503 | 99.0% | 96.6% |
| Exited, 1996–2004 | 232 | 41.8% | **10.8%** |
| Exited, 2005–2009 | 130 | 48.5% | **19.2%** |
| Exited, 2010–2014 | 53 | 62.3% | 37.7% |
| Exited, 2015–2019 | 97 | 86.6% | 79.4% |
| Exited, 2020–2026 | 111 | 81.1% | 74.8% |

**How to read it.**
- Matching is by **ticker only**. Renames (e.g., ABC → COR, ANTM → ELV) appear as "not found", which biases coverage **down**. Reused tickers can produce false matches, which biases it **up**.
- The figures are indicative, not bounds.
- The membership file is itself incomplete (median 467 vs. about 503), so even the denominator under-counts exits.
- A permanent-identifier mapping (CIK from EDGAR) would sharpen these numbers. Even then, before 2015 the shortfall is too large to be a mapping artifact.

## 4. Europe

Fails on #2 (no free survivorship-free price source found) and #3b (ESEF data only from FY2020/21, and incomplete). Following your instruction to decide the primary universe after the gate, I recommend **US data, converted to EUR**. Europe is dropped from the robustness set (plan §9.5) unless a source appears later. That would be a deviation (D-002), logged once you approve it.

## 5. Reduced designs that pass the gate

### R1: S&P 500 single stocks, short sample

- **Sample:** 2015-01 to 2026, about 140 months.
- **Data:** Tiingo prices (free account) plus EDGAR fundamentals and 8-K dates. Constituents rebuilt from the Wikipedia change log, cross-checked against EDGAR.
- **Residual gaps:** delisting returns imputed under a stated rule (Shumway-type: the merger consideration from 8-K for acquisitions, and an explicit haircut for performance delistings). Report a bias bound by re-running with worst- and best-case imputations.
- **Problems:**
  - Once you take out a training window of about 5 years and a final holdout of 2–3 years, roughly **50–70 out-of-sample months** remain. H1–H3 would have very low power, and the Δ(C) bands would be wide.
  - Tiingo's free tier is "personal use". The terms must be checked before any derived data is published.
  - One account creation by you is required.

### R2: portfolio-level assets, long sample (recommended as primary)

- **Assets:** the 49 (or 30) French industry portfolios, and/or characteristic-sorted portfolios. These are survivorship-free and include delisting returns (CRSP-based), and they are free.
- **Sample:** monthly from **1999-01** in EUR (ECB FX), about 330 months. A longer USD-only pre-sample (from 1963) can be used for training only, if its use is pre-registered.
- **Signals:** portfolio-level characteristics: momentum, reversal, volatility, beta, and the aggregated valuation ratios French publishes for industries (sum BE / sum ME). ML then forecasts industry returns, i.e., industry rotation (Moskowitz & Grinblatt 1999 [M]).
- **Implementation layer:** each asset is mapped to a tradable UCITS sector ETF on TR (plan-eligible). TER and tracking difference enter as an explicit frictions item.
- **Why it suits the research question:**
  - A €50–€5,000 investor cannot hold 50 single stocks at €1 per order. A handful of ETFs is the realistic action space.
  - The fee–capital trade-off is unchanged.
  - The savings-plan channel is *more* relevant, since ETFs are the plan-eligible instruments.
- **Cost:**
  - Weaker link to the stock-level ML literature (GKX). Layer A becomes an industry-level prediction problem, where cross-sectional N is about 49, not about 500.
  - Plan eligibility history is still an assumption (#8).
- **Material change:** the asset universe and the estimand of H1/H2 change. This needs approval and a deviation entry.

### R3: hybrid (my recommendation)

R2 is the **primary**, pre-registered design. R1 is a **secondary** stock-level check on 2015+, reported with its bias bound and labelled exploratory. This keeps a single-stock ML component for the CV value without letting a biased panel drive the headline Δ(C).

## 6. Decisions needed

| # | Decision | Options | My recommendation |
|---|---|---|---|
| 1 | Reduced design | R1 / R2 / R3 | **Decided: R3** (2026-11-19) |
| 2 | Primary universe | US (EUR-converted) / Europe | US; drop Europe from robustness (D-002) |
| 3 | EDGAR User-Agent | The SEC requires a contact in the User-Agent. Under my privacy rules I may not put your email into requests without your explicit consent. | You choose the contact string (e.g., a project email) |
| 4 | Tiingo account (only if R1 or R3) | You create a free account; the key goes in an env var, never committed | Needed only for R1/R3 |
| 5 | Plan-eligibility assumption | (a) today's eligible list applied to the whole history; (b) every UCITS sector ETF eligible from launch | (b), with (a) as sensitivity |

**Exit criterion status (plan §0):**
- gap statement ✅
- frictions register: broker ✅, tax ⏳
- tax scope ⏳
- **feasibility gate: fails as designed, passes as R2/R3**, pending approval
- pre-registration ⏳
