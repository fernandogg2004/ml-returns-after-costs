# Half-spread calibration: results

**Run:** `scripts/frictions/estimate_spread.py` at commit `c776d48` (clean tree), manifest hash `f27d89b8…`, 2026-11-20. Output: `experiments/spread/estimate.yaml`, with one `calibration` row in `experiments/log.csv`. The values are copied into `config/frictions.yaml` (`broker.spread`), and a test checks that the two agree.
**Specification:** `docs/math/spreads.md` (approved 2026-11-20; deviation D-006).
**Status:** **calibration** of a friction parameter. It is not a hypothesis test, and nothing here enters a multiple-testing family.
**Data:** Deutsche Börse monthly ETF & ETP Statistic, 2020-10 → 2023-09, all pre-holdout. 33 usable months for every ETF (2021-09..11 have no XLM). Order size €100,000 round trip.

---

## 1. Estimates (one-way half-spread $s$, bp)

| Group | S1: daily XLM/2 (primary) | IQR over months | IQR over ETFs | S3: 17:00–17:30 iXLM/2 | IQR over months |
|---|---:|---:|---:|---:|---:|
| P0: iShares Core S&P 500 (Acc) | **1.86** | 1.61 – 2.14 | — | 2.09 | 1.70 – 2.36 |
| IND: 10 S&P 500 sector ETFs | **10.25** | 8.55 – 10.62 | 8.01 – 11.38 | 4.96 | 4.35 – 5.57 |

- **Scenarios** (fractions in `frictions.yaml`):
  - S0 = 0
  - S1 as above
  - S2 = 2 × S1: 3.72 bp for P0, 20.51 bp for IND
  - S3 as above
- **Per sector ETF** (median over months, bp): Information Technology 5.42 is the lowest, Energy 12.23 the highest. The other eight range from 6.70 to 11.87.
- **The IQRs are descriptive.** The 10 sectors share market-wide liquidity shocks, so their spread is not 10 independent observations (spreads.md §4).

## 2. Economic meaning

The spread cost of a one-way order of size $V$ is $sV$. It equals the €1 fixed fee $F$ at
$$V^\* = F/s:\qquad V^\*_{P0}\approx \text{€}5{,}370,\qquad V^\*_{IND}\approx \text{€}975\quad(\text{S1}).$$
- **Small orders:** for orders below $V^\*$, the fixed fee is the larger cost. A €100 monthly contribution placed as a regular order costs about €1 in fees and €0.10 in spread for IND (S1), or €0.02 for P0. Plan instalments (F_plan = €0, primary) pay the spread only.
- **Consistency with the plan's premise:** this agrees with the premise that, at our capital levels, **the fixed fee, not the proportional spread, is the dominant friction** (literature_review.md, "Differs" note). It is now quantified for this calibration.
- **Larger trades:** for trades of several thousand euros (large C₀, rebalancing), the IND spread is of the same order as the fee. S2 doubles it.

## 3. Observations

- **For the sector ETFs, the near-close spread is about half the daily average** (4.96 vs 10.25 bp). For P0 the two are similar (2.09 vs 1.86).
  - *Empirical hypothesis, not tested:* the daily average includes Xetra hours before the US cash market opens, when the underlying sector baskets cannot be hedged in their home market.
  - The plan makes no claim on this, and no test was run.
  - S1 (the daily average) stays the primary value as registered. It is therefore **conservative** relative to execution at the close for IND.
- **No month is negative or missing** for the target ETFs (the Proposition 1 check in spreads.md §5.3 passes). Both coverage gates pass with 33 months.

## 4. What these results do and do not justify

**They justify:**
- Using S1 as a measured, conservative upper bound (Proposition 1) on the small-order **Xetra** half-spread of these ETFs during 2020-10..2023-09.
- The scenario range S0–S3 for sensitivity analysis.

**They do not justify:**
- Any claim about **TR's actual execution prices**. TR prices come from its own or a partner venue's quotes, so equality with Xetra is modeling assumption M1. S2 is a stress value, not an estimate.
- Spreads in periods outside the window. The window starts after March 2020 and excludes the 2008 crisis, so stressed-market spreads are not represented except through S2. The simulator applies a constant $s$ to paths drawn from 1999 onward (a *modeling assumption*).
- Spreads for the 49 French industries. These are hypothetical ETFs. Applying the median of 10 real sector funds to them is a modeling assumption, as with the TER.
- How tight the upper bound is. The quoted half-spread is not published, so the gap between S1 and the true small-order cost is unknown. S0 bounds it from below.

**Still open (spreads.md §7):** Deutsche Börse's snapshot frequency and the treatment of insufficient depth in the monthly XLM.
