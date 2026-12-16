# Pre-registration (Step 0.6)

**Status:** FROZEN on 2026-11-19, approved, including all seven proposals in §10 (the [PROPOSED] items are approved). Changes from here on go only to `docs/deviations.md`, before any evaluation they could affect.
**Design:** R3 (D-002). Primary: Fama–French **49 industry portfolios** in EUR. Exploratory: S&P 500 single stocks from 2015.
**Choices fixed on 2026-11-19:** 49 industries · P0 = US-market savings plan · γ ∈ {2, 5, 10} · capital grid varies C₀ with fixed contribution.

Items marked **[PROPOSED]** were proposals when first drafted; all were approved. Everything else follows from decisions already approved.

---

## 1. Data, universe and sample

**1.1 Assets.**
- Value-weighted returns (with dividends) of the 49 French industry portfolios, monthly and daily, plus the French US market return for P0.
- Each industry is traded through a **hypothetical accumulating UCITS ETF**. Its returns are the industry return less a TER drag. *Modeling assumption*: no tracking error beyond TER.
- TER values for the synthetic industry ETFs and for P0's S&P 500 UCITS ETF are to be verified and entered in `frictions.yaml` before Phase 5. Plan eligibility is assumed for all of them **[PROPOSED]**, as in data audit decision 5.

**1.2 Currency.**
- EUR returns: $r^{EUR}_{i,t+1}=(1+r^{USD}_{i,t+1})X_{t+1}/X_t-1$, with $X$ = EUR per USD from ECB reference rates. These exist from 1999-01, so EUR returns are defined from 1999-02.
- **Lemma (pre-1999 training is currency-neutral for the target used):**
  - The cross-sectionally demeaned EUR return satisfies $\tilde r^{EUR}_{i,t+1} = (X_{t+1}/X_t)\,\tilde r^{USD}_{i,t+1}$.
  - So it is a common positive multiple of the USD one, and **cross-sectional ranks are identical**.
  - *Proof:* $r^{EUR}_i-\bar r^{EUR}=(X_{t+1}/X_t)(r^{USD}_i-\bar r^{USD})$. ∎
  - Hence USD data before 1999 may be used **for training only**.

**1.3 Data snapshot and final holdout.**
- One snapshot of all sources is taken and hashed. Let $M_{end}$ be the last complete month in the French files.
- **Final holdout** $\mathcal H$ = the last **36 months** up to $M_{end}$. It is recorded in `config/` at snapshot time and **never read before the final step**.

**1.4 Periods.**

| Block | Months | Use |
|---|---|---|
| Training pre-sample | 1970-01 → 1999-12 (USD; features need data from 1965) | model fitting only |
| OOS forecasting sample $\mathcal O$ | 2000-01 → start of $\mathcal H$ − 1 (≈ 285 months) | Layer A, H1–H2 |
| Policy calibration $\mathcal K$ | 2000-01 → 2011-12 (144 months of OOS forecasts) | choosing P3/P4 parameters and the model used in Layer C |
| Policy evaluation $\mathcal E$ | 2012-01 → start of $\mathcal H$ − 1 (≈ 141 months) | Layers B/C, H4–H5 |
| Final holdout $\mathcal H$ | last 36 months | single final evaluation |

## 2. Features, target and walk-forward

- **Target:** the cross-sectionally demeaned next-month EUR return $\tilde r_{i,t+1}$.
  - *Justification:* all active policies are fully invested in risky assets (no cash timing, **[PROPOSED]**).
  - With the budget constraint $\mathbf 1^\top w=1$, adding a constant to $\hat\mu$ shifts the mean–variance objective by a constant, so the argmax is unchanged. Only relative forecasts matter.
- **Characteristics** (industry level), rank-normalized to $[-1,1]$ each month using month-$t$ data only:
  - momentum 12–1
  - 1-month reversal
  - volatility (from daily returns, 1 month and 12 months)
  - market beta (60-month rolling)
  - BE/ME (French annual series, usable from July of year $t$; *modeling assumption* of availability)
  - average firm size
  - number of firms
- **Macro inputs** (LightGBM only): term spread, default spread, and trailing market volatility, using ALFRED vintages where they exist.
- **Walk-forward:**
  - Expanding window, refit every January.
  - The **validation block** (hyperparameters, early stopping) is the 60 months immediately before the test year.
  - **Purge:** drop every training or validation observation whose label month is in the test year. This is the single feature month just before the boundary.
  - **Embargo = 0.** Labels are one month and non-overlapping, and features use only past data. So the only leakage channel is the shared boundary label, which the purge removes.

## 3. Models (core)

1. **Benchmarks:** zero forecast; historical cross-sectional mean (expanding).
2. **Linear:** OLS-3 (momentum, BE/ME, size); ridge; elastic net. Solved via SVD or coordinate descent, never with explicit inverses.
3. **LightGBM.**

The advanced track (NN1–NN5, autoencoder, LSTM/TCN) is out of the confirmatory set. H3 is registered by an **amendment before any deep model is evaluated** (§6).

**Risk:**
- EWMA, GARCH(1,1) and HAR-RV for each industry's monthly volatility.
- Covariance: Ledoit–Wolf, scaled-identity target, on 60 months.

## 4. Policies (plan §7.7, made concrete)

Common target: $w^* = \arg\max_{w\ge0,\ \mathbf 1^\top w=1} \hat\mu^\top w-\tfrac{\gamma}{2}w^\top\hat\Sigma w$, using the same γ as the risk profile.

The initial capital $C_0$ is invested at $t=0$ by regular order(s), **identically for A and P**: one market-ETF buy for P0, and orders to $w^*$ for the active policies.

| Policy | Rule |
|---|---|
| **P0** | Monthly plan purchase of the US-market ETF with contribution $a$ on the plan day; never sells |
| **P1** | Every month, regular orders to reach $w^*$ exactly (naive) |
| **P2** | Contributions only: the monthly plan allocation $b$ solves §7.5 (QP). The plan allocation may be changed up to the day before execution (Client Agreement App. 6 §IV.2). Never sells. |
| **P3** | No-trade band: trade asset $i$ only if $|w_i-w^*_i|>\delta$, back to $w^*_i$. Contributions as in P2. $\delta$ is chosen on $\mathcal K$. |
| **P4** | Single-period MIQP (§7.4) with immediate tax, FIFO lot matching, an optional no-rebuy-after-loss constraint, and cardinality/minimum-position parameters chosen on $\mathcal K$ |
| Kelly ($\gamma=1$, 2nd-order) | Reported as a benchmark only |

## 5. Economic design (Layer C)

| Item | Value |
|---|---|
| Capital grid $C_0$ (€) | 50, 100, 250, 500, 1,000, 2,500, 5,000, 10,000, 25,000, 50,000 |
| Contribution $a$ (€/month) | **100 primary**; 50 and 250 sensitivity |
| Horizon | **10 years primary** (120 months) **[PROPOSED]**; 5 and 20 sensitivity |
| γ profiles | 2 (aggressive), 5 (balanced, **primary**), 10 (conservative) |
| Frictions | F = €1, F_plan = €0 (primary); plan day 2; close + half-spread; tax on, current law; O1-a/O2-a/O3-a |
| Reported wealth | Terminal after-tax liquidated wealth (CE estimand) and pre-liquidation wealth |

**Estimand.** $\Delta_\gamma(C_0)=CE_\gamma^{A}(C_0)-CE^{P0}_\gamma(C_0)$, where the expectation is over the **joint law of monthly returns and forecasts**. Δ/C₀ is reported alongside.

**Estimator: two-level stationary bootstrap [PROPOSED].** The plan §9.3 needs this clarification.
- **Two sources of uncertainty, kept separate:**
  - **Monte Carlo error** comes from the finite number of simulated paths $M$. It can be reduced at will.
  - **Sampling error** comes from the single observed history $\mathcal E$ of about 141 months. This is the one that matters.
- **Inner level:** from a history, draw $M$ paths of 120 months by stationary bootstrap of **whole months**. A month is the daily industry returns, forecasts and risk forecasts together. Run every policy on the **same** paths (common random numbers) and compute $\widehat\Delta$ as in plan §9.3.
- **Outer level:** draw $B$ pseudo-histories $\mathcal E^{*b}$ from $\mathcal E$ by stationary bootstrap, and recompute $\widehat\Delta^{*b}(C_0)$ on each with fresh inner paths. The spread of $\widehat\Delta^{*b}$ estimates sampling error. It also includes Monte Carlo error, so the bands are conservative.
- **Block length:** Politis–White automatic selection, computed on $\mathcal K$ (not on $\mathcal E$).
- **Budget:** $B=500$, $M=200$ for P0–P3. If benchmarking shows P4 is too costly, P4 uses $B=100$, $M=100$ and is labelled accordingly. Variance reduction from common random numbers vs. independent draws is reported.
- **Caveat stated in advance:** 120-month paths are drawn from a 141-month history, so effective information is small and bands are expected to be wide. A wide band is a finding, not a failure.

**Bands and break-even.**
- Sup-t simultaneous bands over the 10 grid points.
- Inner and outer break-even sets $\{\ell\ge0\}\subseteq\mathcal B\subseteq\{u\ge0\}$, on the grid only.
- The proportion of outer replicates with 0, 1 or ≥ 2 sign changes of $\widehat\Delta^{*b}$ across the grid, interpreted as in plan §1.3 (not a posterior probability).

## 6. Hypotheses, estimands, tests and multiplicity

Significance level α = 0.05. HAC: Newey–West with lag $\lfloor 4(T/100)^{2/9}\rfloor$, plus fixed-b critical values as a robustness check.

| H | Estimand | Test | Family / correction | Sample |
|---|---|---|---|---|
| **H1** | For each characteristic $k$ (8 of them): mean monthly Spearman IC between $z_{k,t}$ and $\tilde r_{t+1}$ | One-sided $t$ on IC mean, HAC | Holm across the 8 characteristics | $\mathcal O$ |
| H1-model | Mean IC of the ridge and LightGBM forecasts | Same | Holm across 2 | $\mathcal O$ |
| **H2** | $\mathbb E[\bar L^{ridge}_t-\bar L^{LGBM}_t]$, where $\bar L_t$ is the cross-sectional mean squared forecast error | One-sided DM, HAC | Holm across 2 (LightGBM vs. ridge, LightGBM vs. elastic net); Clark–West for OLS-3 ⊂ ridge features, reported separately | $\mathcal O$ |
| **H3** | Deep vs. GARCH/HAR expected QLIKE difference | DM; equivalence via TOST with margin ε | **Registered by amendment before deep models run.** The core EWMA/GARCH/HAR comparison is descriptive. | $\mathcal O$ |
| **H4** | $\Delta_5(C_0)$ for P2, P3, P4 vs. P0 at the primary configuration | Sup-t band at level $1-0.05/3$ for each policy (Bonferroni across 3) | Confirmatory: 3 bands | $\mathcal E$ |
| **H5** | $CE^{P_j}-CE^{P1}$ for $j\in\{3,4\}$, primary configuration | Sup-t band at level $1-0.05/2$ | Confirmatory: 2 bands | $\mathcal E$ |

**Everything else is secondary or exploratory.** That includes the other γ values, fees, F_plan = 1, contributions, horizons, O1–O3 alternatives, tax off, two-month rule off, the R1 stock panel, MCS, and SHAP. It is reported with nominal bands and no confirmatory claims.

**Equivalence claims are made only via TOST with a pre-registered margin.** No margin is registered except through the H3 amendment, so **no equivalence claims** are made in the core.

## 7. Selection rules, fixed before the holdout

- **Model used in Layer C:** whichever of ridge and LightGBM has the lower mean validation loss **pooled over the refits whose test years fall in $\mathcal K$**. It is decided before $\mathcal E$ is used for anything in Layer C.
- **Policy parameters** (δ for P3; cardinality, minimum position and the no-rebuy switch for P4): maximize $\widehat{CE}_5$ on bootstrap paths from $\mathcal K$ at $C_0=1{,}000$ **[PROPOSED reference capital]**.
- **Reported set:** **all** of P0–P4 at all grid points. There is no "best policy" selection. The headline is the H4 table.
- **Holdout procedure** (one run, after everything above is frozen):
  - (i) Layer A metrics (IC, $R^2_{oos}$, DM vs. ridge) on $\mathcal H$
  - (ii) each policy run on the **single realized 36-month path** for every $C_0$, reporting realized after-tax wealth, fees and taxes
  - A 36-month single path cannot estimate a 10-year CE, so (ii) is **descriptive**. This limit is stated now.

## 8. Experiment log and overfitting diagnostics

- Every run that produces an OOS number is appended to `experiments/log.csv` before its result is inspected. Columns are defined in the file header.
- The **count of distinct configurations tried** feeds the deflated Sharpe ratio (number of trials $N$).
- Runs on $\mathcal K$ for calibration are logged with `purpose = calibration`.

## 9. Anti-leakage checklist bindings

This is the anti-leakage checklist applied to R3:
- Industry membership is French's, as of formation. *To verify in Phase 1*: whether French assigns industries with historical or current SIC codes. If current, that is a look-ahead in industry composition, and it gets documented and bounded.
- BE/ME is usable from July of year $t$.
- Normalization uses month-$t$ data only.
- Forecasts never use $t+1$ data.
- Hyperparameters use only validation blocks before the test year.
- $\mathcal H$ is untouched.

## 10. Decisions requested

1. **No cash timing:** active policies are fully invested in the 49 industries, which justifies the demeaned target.
2. **Horizon:** 10 years primary.
3. **Two-level bootstrap** design and budget ($B=500$, $M=200$; P4 fallback).
4. **Confirmatory set:** H4 = {P2, P3, P4} vs. P0 and H5 = {P3, P4} vs. P1, both at γ=5, €100/month, F_plan=0, with Bonferroni within each family.
5. **Reference capital** for policy calibration: €1,000.
6. **Plan eligibility:** all synthetic industry ETFs eligible.
7. **H3 deferred** to an amendment before the advanced track.

## Amendment A-1: H3 (registered 2026-12-14, before any deep model was run)

Approved; full specification in `docs/math/h3_deep_volatility.md`. At the time of registration no LSTM or TCN forecast existed on any sample; the EWMA/GARCH/HAR losses on 𝒪 had been reported descriptively in Phase 4.

- **Estimand:** $\delta_m=\mathbb E[\bar L^m_t-\bar L^{\text{GARCH-N}}_t]$ on 𝒪 (forecast months 2000-01 → 2023-08), $m\in\{\text{LSTM},\text{TCN}\}$, $\bar L_t$ the cross-industry mean QLIKE on the common sample.
- **Benchmark:** GARCH(1,1) Gaussian QMLE, the specification registered as primary in Phase 4. HAR and GARCH-t are reported descriptively.
- **Tests:** two-sided DM with Newey–West HAC (lag $\lfloor4(T/100)^{2/9}\rfloor$), α = 0.05, Holm across the 2 comparisons; TOST with margin **ε = 0.0157** (the QLIKE cost of a 20% proportional variance error, Proposition 1 of the spec), Holm across the 2 comparisons. Verdicts: better, worse, equivalent or inconclusive.
- **Models and protocol:** fixed in spec §4 (global LSTM and TCN, L = 126, H ∈ {16, 32} chosen on validation, 5 seeds, annual refit, 8-year training and 2-year validation windows, QLIKE loss, deterministic CPU).
- **Development:** engineering on simulated data and on test years 1980–1999 only. The code is frozen by commit before the first run on 𝒪; any later change is a logged deviation.
