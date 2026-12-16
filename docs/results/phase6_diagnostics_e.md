# Phase 6(h4): diagnostics on 𝓔 (diagnostics.md)

Written after every h4 run was logged. Nothing here revises H4 or H5: the confirmatory note (`phase6_confirmatory_e.md`) stands. Everything below is **descriptive, diagnostic or secondary** (diagnostics.md §0). P4 is exploratory (D-008). The holdout was not read.

**Runs and outputs:**

| part | code | outputs | log rows |
|---|---|---|---|
| realized paths, 𝓔 and 𝒦 (§2–§4, §6) | `1cda073` | `0ea8173`: `experiments/phase6/realized/realized_{E,K}.yaml`, `*_returns.parquet` | 29 (descriptive, diagnostic, 1 trial-count) |
| accounting and TC on R0's 1,000 point paths (§4, §5.1) | `8ef95f8` | `6687678`: `realized/r0_paths.{yaml,parquet}` | 7 |
| 4 Shapley scenarios (fs0, ft0, st0, off0) | `2c9d51b` | `c40e5d6`: `experiments/phase6/secondary/*.yaml` | 7 per scenario |
| Shapley decomposition (§5.2) | `2c9d51b` | `414f8fa`: `experiments/phase6/shapley/shapley.yaml` | 3 secondary |

Every row was written before its output was read.

**Provenance notes:**
- The 𝓔 realized run records git hash `8ef95f8`, not `1cda073`. The h4e-3 commit landed while the run was in progress, and the hash is read at the end. `realized_e.py` is identical in both commits, and `script_sha256` pins it.
- **Checks that passed:**
  - Rebuilt R0 paths: every one of the 40,000 W_T values equals R0's committed `job_0.npz`.
  - Shapley totals v(N): equal R0's committed Δ exactly.
  - Efficiency residual (Proposition 4): ≤ 2·10⁻¹² €.
  - Paths: no violation (zero-wealth) path anywhere.
- **Recorder defect (disclosed):** the weight recorder's cash share counts industry ETFs only. For P0, which holds only the market ETF, it reads 1.0, and that number is meaningless. P1–P4 hold only industries, so theirs is correct (≤ 0.3% cash). Nothing else uses it.

**Common setting:** the primary configuration (γ = 5, a = €100, F = €1, F_plan = €0, plan day 2, S1 with s_P0 for P0, tax on, M5), with P3 δ = 0.25 and P4 K = 5, P_min = 0, no-rebuy. The realized path is months 0..140 of 𝓔 (H = 141), with the decision in month m reading origin m − 1.

## 1. The realized 𝓔 path (one draw, descriptive)

Annualized after-tax TWR / MWR / maximum drawdown (TWR index), at C₀ = 50 / 1,000 / 50,000; the window columns give cumulative returns, as a range over those C₀ where they differ:

| | TWR | MWR | MDD | turnover / yr | 2020-02..04 | 2022 |
|---|---|---|---|---|---|---|
| P0 | 13.4 / 13.5 / 12.9% | 11.4 / 11.7 / 12.7% | 0.19 / 0.19 / 0.20 | 0.2–0.3 | −7.8% | −15.1% |
| P1 | 2.4 / 4.3 / 5.6% | 2.6 / 3.0 / 5.4% | 0.21 | 12–13 | −6.4 to −6.8% | −3.0 to −3.5% |
| P2 | 11.2 / 10.9 / 8.9% | 9.6 / 9.5 / 8.7% | 0.20–0.22 | 0.2–0.3 | −7.9 to −9.8% | −2.3 to +10.2% |
| P3 | 10.8 / 11.0 / 9.2% | 9.0 / 9.1 / 9.0% | 0.20 | 0.3 | −7.7 to −9.9% | −2.6 to +5.6% |
| P4 (expl.) | 11.2 / 12.5 / 10.6% | 8.2 / 10.6 / 10.4% | 0.19–0.24 | 0.3–0.7 | −2.8 to −10.1% | +14 to +21% |

- **What it shows:**
  - **Ranking:** on the realized chronology, P0 has the highest TWR at every C₀. P4, P2 and P3 trail it by 1–4 points a year, and P1 by 8–11.
  - **TWR vs MWR:** the MWR is below the TWR for every policy. Contributions arrive late, so the later, partly weaker, years weigh more.
  - **The 2022 window:** P2–P4 avoid most of P0's −15%; P4 even gains 14–21%. This is one window of one path. It is an anecdote, not evidence about skill in drawdowns.
- **2008 (𝒦, in-sample, so the forecasts were fitted on these months):** cumulative over 2007-10..2009-03 is −41% for P0 and −29 to −35% for P1–P3. P4 ranges from −23 to −39% depending on C₀. Being in-sample, this says nothing out of sample.
- **P2 = P3 at C₀ = 10,000:** the band never triggered on this path at that C₀, so P3 traded exactly like P2. This is not an error.

## 2. Transfer coefficient (§4): how much of the forecast reaches the portfolio

Median over R0's first 200 point paths (realized 𝓔 path in brackets). Cap-weighted benchmark, at C₀ = 50 / 1,000 / 50,000:

| | TC (cap) | TC (min-var) | target w* (cap) |
|---|---|---|---|
| P1 | 0.30 / 0.30 / 0.30 [0.30] | 0.42 [0.42] | 0.30 |
| P2 | 0.008 / 0.004 / −0.009 [0.06 / 0.03 / −0.02] | 0.07 / 0.06 / 0.05 | 0.30 |
| P3 | 0.008 / 0.004 / −0.009 [0.06 / 0.03 / −0.02] | 0.07 / 0.06 / 0.05 | 0.30 |
| P4 (expl.) | [0.05 / 0.04 / 0.01] | [0.09 / 0.09 / 0.06] | 0.30 |

- **The target is weak to begin with.** Even w* has TC ≈ 0.30 against the cap-weighted benchmark (0.42 against min-variance). The long-only, fully invested mean-variance target puts only a small part of its active risk on the forecast.
- **P1 transmits all of the target, P2 and P3 almost none.**
  - P1 rebalances to w* every month, so its TC equals the target's.
  - P2 and P3 steer only the €100 contributions and hold an ageing book. Their median TC is 0.004–0.008 at small C₀ and slightly negative at €50,000. The 10–90% range is −0.05 to +0.05.
  - So the "ML policies" P2 and P3 are, in signal terms, close to a passive book: the forecast barely reaches them.
  - This is the TC version of what the cost results already said: the frictions do not only eat P1's returns, they push the frictioned designs away from the signal.

## 3. Where the wealth goes (§5.1, mean over R0's 1,000 paths, H = 120)

At C₀ = 1,000 (paid €13,000), in €:

| | gross P&L G | fees | spread | taxes | W_T |
|---|---|---|---|---|---|
| P0 | 18,625 | 2 | 8 | 3,793 | 27,822 |
| P1 | 7,703 | 1,364 | 1,451 | 1,103 | 16,784 |
| P2 | 16,595 | 36 | 44 | 3,351 | 26,164 |
| P3 | 16,312 | 42 | 46 | 3,289 | 25,935 |

- **P1's frictions are large.** It pays about €1,365 in fees at every C₀: around 1,365 orders at €1, a fixed count. Its spread grows from €1.2k to €13.4k as C₀ goes from 50 to 50,000.
- **P1's gross P&L is also less than half of P0's.** That is not a cost line. The fees and spreads drain invested capital month after month, and P1 holds the target portfolio, which did not outperform.
- **P2 and P3 pay almost nothing in fees and spread (< €130 at C₀ ≤ 1,000).** They lose to P0 through G, not through frictions.
- **Limit (§5.1):** these are the costs paid, not the costs caused. The Shapley decomposition below measures the latter.

## 4. Shapley decomposition of the CE gaps (§5.2, secondary)

v(S) is the CE gap with the friction set S on. φ is each friction's Shapley share, so v(N) = v(∅) + φ_fee + φ_spread + φ_tax exactly. Point estimates in €, with nominal pointwise 95% percentile-t bands. There are 120 dependent intervals (3 comparisons × 4 terms × 10 C₀), so only patterns are read.

**P3 − P1 (the H5 gap):**

| C₀ | total | frictionless v(∅) | φ_fee | φ_spread | φ_tax |
|---|---|---|---|---|---|
| 50 | 7,219 | 5,298 [−372, 10,968] | 1,623 [848, 2,398] | 1,306 [491, 2,121] | −1,008 [−2,227, 212] |
| 1,000 | 8,278 | 6,305 [−541, 13,152] | 1,616 [967, 2,265] | 1,552 [504, 2,599] | −1,195 [−2,713, 323] |
| 10,000 | 17,734 | 15,243 [−1,209, 31,696] | 1,679 [864, 2,493] | 3,812 [656, 6,967] | −3,000 [−6,870, 870] |
| 50,000 | 58,289 | 53,163 [−974, 107,300] | 1,765 [82, 3,447] | 13,593 [675, 26,511] | −10,231 [−25,648, 5,185] |

- **The fee hypothesis for H5 is not supported** (*Empirical hypothesis*, confirmatory note: "most of the gap is P1's fees").
  - φ_fee is about €1.6–1.8k at every C₀, with a band that excludes 0 everywhere. It is a real but **minor** share: 22% of the gap at €50, 20% at €1,000, 9% at €10,000 and 3% at €50,000.
  - φ_spread is of similar size at small C₀ and grows with C₀, as expected for a proportional cost.
  - Taxes **narrow** the gap (φ_tax < 0, band includes 0). A plausible reading, not tested: P1's frequent sales realize losses, which defer its tax.
- **The largest term is the frictionless gap v(∅):** 73–91% of the total. Its band only just includes 0 at every C₀.
  - **Point estimate:** even with no fee, no spread and no tax, P3 beats P1.
  - **The likely mechanism:** P1 holds the forecast target w*, and P3 holds an ageing, near-passive book (§2, TC ≈ 0). So, on this reading, the H5 effect is mostly the target portfolio underperforming, not the cost of trading toward it.
  - That reading is a point estimate with a band touching 0, so it is weaker than the frictions' shares.
- **P2 − P0 and P3 − P0:** the frictions explain almost none of the gap.
  - φ_fee is about −€45 and φ_spread about −€35 at small C₀, both with bands excluding 0; φ_tax is about +€100.
  - The frictionless gap (−€784 at €50, −€17.6k at €50,000) carries nearly all of the total, with very wide bands.
  - So the industry policies' shortfall against the market ETF is not a friction story either.

## 5. PSR and DSR of the realized active returns (§6)

- **The trial count**, logged before any DSR:
  - N = 91 distinct Phase 6 configurations, P0 excluded (sensitivity: N_all = 275 distinct log configurations).
  - V is the variance of the monthly active SRs over the 58 h3 configurations on the realized path, P1–P3 under 18 scenarios plus R0's P1–P4. It falls from 0.0093 (C₀ = 50) to 0.0015 (C₀ = 50,000).
- Monthly SR of the active return against P0, T = 141, at C₀ = 50 / 1,000 / 50,000:

| | SR (monthly) | IR (×√12) | Lo IR | PSR(0) | DSR | DSR, V = 1/(T−1) |
|---|---|---|---|---|---|---|
| P1 | −0.31 / −0.27 / −0.20 | −1.06 / −0.92 / −0.69 | −1.22 / −1.24 / −0.95 | ≤ 0.02 | 0.000–0.001 | 0.000 |
| P2 | −0.09 / −0.11 / −0.13 | −0.32 / −0.39 / −0.44 | −0.37 / −0.42 / −0.40 | 0.13 / 0.09 / 0.07 | ≤ 0.005 | 0.000 |
| P3 | −0.11 / −0.12 / −0.14 | −0.39 / −0.42 / −0.48 | −0.45 / −0.47 / −0.45 | 0.08 / 0.07 / 0.06 | ≤ 0.003 | 0.000 |
| P4 (expl.) | −0.06 / −0.03 / −0.05 | −0.20 / −0.11 / −0.17 | −0.17 / −0.10 / −0.15 | 0.25 / 0.36 / 0.29 | ≤ 0.043 | ≤ 0.003 |

- **Every active SR is negative,** at every C₀, for every policy, so no PSR reaches 0.5 against SR* = 0.
- **After deflating for 91 trials,** the probability that any of them has a true SR above the expected maximum of the trials is at most 4.3% (P4 at €50,000), and below 1% everywhere else.
- **The return series are close to i.i.d.:** first-order autocorrelation |ρ₁| ≤ 0.09, so the Lo correction changes the annualized IR by at most 0.3. Skewness is mild, and kurtosis is 3.4–11 (highest for P1 at large C₀).

## 6. What these results do and do not justify

**They justify:**
- On 𝓔, the forecast reaches the frictioned policies only weakly. P2 and P3 have a transfer coefficient near 0 (median |TC| < 0.01 at C₀ ≤ 1,000), and even the target itself is at 0.30. This holds both on the realized path and across R0's 200 point paths.
- The H5 gap (P3 > P1) is **not mostly fees.** P1's €1 order fees explain about €1.6k of an €8k gap at C₀ = 1,000, and less at larger C₀. Spreads explain a similar or larger, C₀-increasing share. The largest share is the frictionless gap: P3 beats P1 even with no frictions, by point estimate.
- P2's and P3's shortfall against P0 is not caused by frictions. Their fees and spreads are below €130 at C₀ ≤ 1,000 (§3), and the frictions' Shapley shares are below €100.
- On the realized path, no active policy has a positive Sharpe ratio against P0, and none survives deflation for the 91 Phase 6 trials.

**They do not justify:**
- **Any claim from the realized path alone.** It is one draw; the stress windows (2020, 2022, and in-sample 2008) are anecdotes. P4's 2022 gain in particular is one window of an exploratory policy.
- **A significant frictionless gap.** v(∅)'s nominal band includes 0 at every C₀. The bands are pointwise and nominal, over 120 dependent intervals, so the friction shares' exclusions of 0 are also a pattern to read, not a set of findings.
- **"The forecasts have no value."** The TC results say the frictioned policies barely use the forecast, and the frictionless gaps say that holding the target did not pay on 𝓔. They do not separate a weak forecast from a poor translation of it into a long-only, fully invested target. That separation is the VOI contrast (h3, `voi`), not this note.
- **Anything about the holdout.** That is h4h, under the freeze.
- **P4 conclusions.** It is exploratory (D-008); its numbers are reported, not tested.

**Study more:** Shapley values in cost attribution (Shapley 1953), and why one-at-a-time sequences depend on the order when the outcome (here CE) is nonlinear; and the deflated Sharpe ratio's sensitivity to how N and V are defined (Bailey & López de Prado 2014, §3), since both are choices made here, fixed in the spec before the run.
