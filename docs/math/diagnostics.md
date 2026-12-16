# Phase 6(h4): reporting, diagnostics and the holdout freeze — specification

> Status: **approved 2026-12-13**, including all seven decisions in §10. Nothing in this document had been run when it was approved.
> It makes concrete `evaluation.md` §8 (reporting and diagnostics) and §10 (holdout), and plan §9.2 and §9.4. It changes no estimand, level or result of the confirmatory run (`8290c59`) or of h3 (`5e38f9a`).
> **Order of writing (disclosed):** written after the confirmatory and h3 results were seen. Every quantity below is the one listed in `evaluation.md` §8 or plan §9.4. Choices that §8 leaves open are fixed here before any h4 number exists, and §10 lists them for decision.

## 0. Scope and samples

| item | sample | status |
|---|---|---|
| TWR, MWR, drawdown, turnover, stress windows (§2, §3) | the **realized 𝓔 path** (2012-01..2023-09, H = 141), every $C_0$ in the grid | descriptive |
| transfer coefficient (§4) | realized 𝓔 path; distribution on 200 point-estimate paths of R0 | descriptive |
| wealth decomposition, accounting (§5.1) | the $M_0=1{,}000$ point-estimate paths of R0 (seed 20261127) | descriptive |
| Shapley decomposition of P3 − P1 (§5.2) | R0 and 7 friction scenarios, secondary budget, common paths | secondary, nominal bands |
| PSR and DSR (§6) | realized 𝓔 path | diagnostic |
| holdout freeze (§7) | — | binding procedure |

**The realized path.** Every policy runs once on the actual chronology of 𝓔: index path $(0,1,\dots,140)$, primary configuration, $H=141$, the bundles of `load_store("E")`.
- **Information set:** unchanged from the simulator. The decision in month $m$ uses the bundle of origin $m-1$ (`evaluation.md` §11), so no realized future quantity enters.
- It is **one draw**: it estimates no expectation, and no band is attached to it (prereg §7 states the same limit for the holdout).

## 1. Notation and units

- **Months.** $k=0,\dots,H-1$. $V_k$ is mark-to-mid value (holdings at mid plus cash) at the close of the last trading day of month $k$ (`PathResult.monthly_wealth`). €.
- **Flows.** $f_k=a+C_0\mathbf 1\{k=0\}$ is credited to cash at step 2 of month $k$, before any trade (`simulator.md` §3). €.
- **Terminal value.** $W_T$ is after-tax liquidated wealth (`wealth_after_tax`). €.
- **Costs** are accumulated in the `Account`:
  - fees $\Phi$;
  - spread cost $S=\sum_{\text{trades}}|g-n\,P^{mid}|$;
  - taxes $\Theta=\sum_y \text{tax}_y$, including the terminal year.
  - All in €.
- Returns are monthly and dimensionless. No risk-free rate is deducted: no EUR short rate is in the data snapshot, and it cancels in every active quantity (§6).

## 2. Time- and money-weighted returns (plan §9.4)

**Definition (TWR).** $r_k=\dfrac{V_k}{V_{k-1}+f_k}-1$, with $V_{-1}=0$, and $R^{TW}=\prod_k(1+r_k)^{12/H}-1$ annualized.
- In the last month, two versions are reported: $V_{H-1}$ (pre-liquidation) and $W_T$ (after liquidation and terminal tax).

**Lemma 1 (exactness of the TWR).** In this simulator, $r_k$ is the exact return, net of all costs, on the money at work in month $k$.
- *Proof.* $f_k$ enters as cash at the start of month $k$, before any price is observed in month $k$. Just after the credit, the account is worth exactly $V_{k-1}+f_k$, at the prices of the previous close. Every later change of value within month $k$ comes from prices, fees, spreads and taxes; nothing else enters or leaves the account. So $V_k/(V_{k-1}+f_k)$ is the gross return on the money at work in month $k$. ∎
- **Caveat (not a theorem):** the flow does change the *composition* (the policy decides what to buy with it), so $r_k$ depends on the policy's response to the flow. That is intended: it is the policy's return.
- **Taxes and forced sales** are costs inside a month, not external flows, so they reduce $r_k$. This is consistent with an after-tax CE.

**Definition (MWR).** $R^{MW}$ is the annualized rate $\rho$ that solves $g(\rho)=\sum_{k=0}^{H-1}f_k(1+\rho)^{(H-k)/12}-W_T=0$.
- Flows are taken at the start of month $k$, $W_T$ at the end of month $H-1$.

**Proposition 2 (MWR exists and is unique).** If $f_k\ge0$ for all $k$, at least one $f_k>0$, and $W_T>0$, then $g$ has exactly one root in $\rho>-1$.
- *Proof.* Let $x=1+\rho>0$. Then $g$ is strictly increasing in $x$, since every term $f_kx^{(H-k)/12}$ with $f_k>0$ has a positive exponent. Also $g\to-W_T<0$ as $x\downarrow0$, and $g\to+\infty$ as $x\to\infty$. ∎
- Computed with `brentq` on a bracket that contains the root by the proof. Where $W_T\le0$, no MWR is reported, and the path is counted (the CE rule of `evaluation.md` §3).

**Why both are reported:** contributions are never counted as profit. TWR measures the policy's return; MWR measures the investor's, weighted by when money was paid in.

## 3. Drawdown, turnover and stress windows

- **Maximum drawdown** of the TWR index $I_k=\prod_{j\le k}(1+r_j)$: $\max_k(1-I_k/\max_{j\le k}I_j)$. Not of $V_k$: contributions would hide losses.
- **Turnover:** $\sum_{\text{trades}}|g|\big/\big(\tfrac1H\sum_k V_k\big)$, annualized. Plus fees $\Phi$, spread cost $S$, taxes $\Theta$, the number of orders, dropped orders, forced sales, and deferred losses at $T$.
- **Information ratio against P0:** $\mathrm{IR}=\sqrt{12}\,\bar d/s_d$, with $d_k=r_k^{A}-r_k^{P0}$.
- **Stress windows**, fixed now, before any h4 number:

| window | months | where | status |
|---|---|---|---|
| 2020 | 2020-02..2020-04 | realized 𝓔 path | descriptive |
| 2022 | 2022-01..2022-12 | realized 𝓔 path | descriptive |
| 2008 | 2007-10..2009-03 | realized 𝒦 path (2000-02..2011-12) | descriptive, **in the calibration sample** |

- In each window, report the cumulative TWR of each policy, its active return against P0, and its drawdown.
- **2008 lies in 𝒦,** where δ and the P4 settings were chosen (`evaluation.md` §8 excluded it for that reason). **Decision §10.4:** report it, labelled in-sample, or omit it.

## 4. Transfer coefficient (plan §9.2; definition approved in `evaluation.md` §8)

**What is left open by §8, and fixed here:**

1. **The benchmark $b_m$, in industry space.** P0 holds only `_MKT`, while $\Delta w$ and $\hat\Sigma$ live in the 49-industry space.
   - **Proposal (primary):** $b_m$ = industry market-cap weights at the end of month $m-1$, $b_{i,m}\propto n_{i,m-1}\,\bar s_{i,m-1}$, from French's number of firms and average firm size (S1). They are point in time, known at the decision.
   - **Modeling assumption:** P0's ETF (S&P 500) is close to the cap-weighted 49-industry portfolio (all CRSP firms). It is not exact: the universe and the weights differ.
   - **Secondary benchmark:** $b^{mv}_m$, the long-only minimum-variance portfolio under $\hat\Sigma_m$ (the $\gamma\to\infty$ limit of the target). It carries no forecast, so $\Delta w$ against it isolates the forecast-driven tilt. Against $b_m$, the tilt also includes low volatility and industry-vs-market (`policies.md` §7).
2. **The forecast:** $\alpha_m=\hat\mu_m-\bar{\hat\mu}_m\mathbf1$, M5, from origin $m-1$. Demeaned, because only relative forecasts move the target (`policies.md` §1). The units are monthly return; TC is dimensionless.
3. **The implemented weights $w_m$:** holdings after all of month $m$'s executions, valued at the plan-day close, normalized over the invested value.
   - The cash share is reported separately.
   - A month with no invested value has no TC.
4. **Per month and policy:** $TC_m$ for P1–P4 and for the target $w^*_m$ itself. **The friction loss is $TC_m(w)-TC_m(w^*)$** (the key question of plan §9.2), averaged over months per policy and $C_0$.
   - P0 is excluded, since $\Delta w\equiv0$ against its own benchmark, so its TC is undefined.

**Computation (Lemma 3).** Let $\hat\Sigma=LL^\top$ (Cholesky). Then $TC=\dfrac{(L^\top\Delta w)^\top(L^{-1}\alpha)}{\|L^\top\Delta w\|\,\|L^{-1}\alpha\|}$, and this equals the symmetric-root form of §8.
- *Proof.* $(L^\top\Delta w)^\top(L^{-1}\alpha)=\Delta w^\top\alpha$, $\|L^\top\Delta w\|^2=\Delta w^\top\hat\Sigma\Delta w$, and $\|L^{-1}\alpha\|^2=\alpha^\top\hat\Sigma^{-1}\alpha$. The same three numbers appear in the symmetric-root form. ∎
- $L^{-1}\alpha$ comes from a triangular solve. No inverse is formed.
- Conditioning: $\kappa(\hat\Sigma)\le\lambda_{\max}/(\delta\bar\sigma^2)$ under Ledoit–Wolf (`policies.md` §1). It is reported per month.

**Distribution:** on 200 of R0's point-estimate paths (the first 200, by index), with the same quantities per month. These give the spread of the mean TC across paths. This is descriptive: the paths are resampled from one history.

**Reference:** Clarke, de Silva & Thorley (2002), *Portfolio constraints and the fundamental law of active management*, FAJ 58(5). The fundamental law is an **approximation**: $IR\approx TC\cdot IC\cdot\sqrt{BR}$. It is used here only to interpret, never to estimate.

## 5. Wealth decomposition

### 5.1 Accounting (plan §9.4), per path

**Definition.** $G:=W_T-C_0-\sum_kf_k+\Phi+S+\Theta$, the investment profit at mid prices before costs. So
$$W_T=\underbrace{C_0+\textstyle\sum_k f_k}_{\text{paid in}}+G-\Phi-S-\Theta.$$
- This is an identity by definition, not a finding. $G$ is a residual, and the other four terms are measured independently by the `Account`.
- **Check:** $G$ is recomputed independently as $\sum_{\text{trades}}$ (realized mid P&L) plus unrealized mid P&L at liquidation, and must agree to $10^{-6}$ € per path.
- Reported: the mean and the 10/50/90% quantiles of each term over the 1,000 paths, per policy and $C_0$.
- **Limit:** frictions also change what a policy trades (P1's buys are trimmed to available cash). So $\Phi+S+\Theta$ is the cost *paid*, not the cost *caused*. §5.2 measures the latter.

### 5.2 Counterfactual: Shapley decomposition of P3 − P1 (tests the post-hoc fee hypothesis for H5)

- **Estimand (secondary).** Let $v(S)$ = $CE^{P3}-CE^{P1}$ with friction set $S\subseteq\{\text{fee},\text{spread},\text{tax}\}$ switched **on**. The rest is off: F = 0, S0, tax off, respectively.
- **Shapley value of friction $i$** (Shapley 1953):
$$\varphi_i=\sum_{S\not\ni i}\frac{|S|!\,(2-|S|)!}{3!}\,\big[v(S\cup\{i\})-v(S)\big].$$
- **Proposition 4 (efficiency).** $v(N)=v(\emptyset)+\sum_i\varphi_i$, where $N$ is all three frictions.
  - *Proof.* The standard efficiency property: every ordering of the three frictions telescopes from $v(\emptyset)$ to $v(N)$, and $\varphi_i$ is the average over orderings of $i$'s increment. ∎
  - So the H5 gap splits exactly into the frictionless gap $v(\emptyset)$ (policy design, rebalancing noise) plus one term per friction, whatever the order. This is why Shapley is used, and not a one-at-a-time sequence, which depends on the order because CE is nonlinear.
- **Runs.** The 8 subsets. 4 exist on R0's seed: R0 = $N$, f0, s0 and taxoff. 4 are new: fee+spread off, fee+tax off, spread+tax off, all off. Same seed and budget, so all 8 share paths (Lemma 3 of `secondary_runs.md`) and every $\varphi_i$ is a CRN difference.
- **Bands:** per replicate $b$, $\varphi^{*b}_i$ from the 8 replicate CEs; nominal pointwise 95% percentile-t, as in §1 of `secondary_runs.md`.
- **Cost:** 4 × 3.3 h ≈ 13 h on 12 cores. Logged before inspection.
- **The same decomposition is reported for P2 − P0 and P3 − P0,** at no extra compute (same runs).

## 6. Probabilistic and deflated Sharpe ratios (Bailey & López de Prado 2012, 2014)

- **Series:** the monthly active returns $d_k$ of each active policy against P0 on the realized 𝓔 path, per $C_0$, with $T=141$.
- **Statistic:** $\widehat{SR}=\bar d/s_d$ (monthly, not annualized), with skewness $\hat\gamma_3$ and kurtosis $\hat\gamma_4$.
- **PSR:**
$$\mathrm{PSR}(SR^*)=\Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}{\sqrt{1-\hat\gamma_3\widehat{SR}+\tfrac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right),\qquad SR^*=0.$$
- **DSR:** PSR with $SR^*=SR_0$, where
$$SR_0=\sqrt{V}\Big[(1-\gamma_E)\,\Phi^{-1}(1-\tfrac1N)+\gamma_E\,\Phi^{-1}(1-\tfrac1{Ne})\Big],$$
  and $\gamma_E$ is the Euler–Mascheroni constant.
- **Assumptions (stated, not verified):**
  - The variance formula (Mertens 2002) assumes **i.i.d.** returns. $d_k$ may be autocorrelated, so the lag-1 autocorrelation is reported, and the Lo (2002) adjusted SR is given as a sensitivity.
  - $SR_0$ is the expected maximum of $N$ **independent** trial SRs with variance $V$. The trials here are strongly dependent, so $N$ overstates the effective number and DSR is conservative. Stated, not corrected.
- **Choices that need a decision (§10.3):**
  - **$N$, the number of trials.** Primary: the number of distinct Layer-C configurations whose CE was computed on 𝒦 or 𝓔 in Phase 6 (calibration grid points, the confirmatory policies, the 22 secondary scenarios × policies, and P4). Counted by a script from `experiments/log.csv` and the calibration files, and logged before any DSR is computed. Sensitivity: all distinct configurations in the log (275 today).
  - **$V$, the variance of trial SRs.** Primary: the cross-sectional variance of $\widehat{SR}$ over the active (policy × scenario) configurations of h3, each run once on the realized 𝓔 path. That is about 70 cheap single-path runs. Sensitivity: $V=1/(T-1)$, the sampling variance of $\widehat{SR}$ under a zero-SR i.i.d. null.
- **Scale of the bar** (*approximation*, for orientation only): under the sensitivity $V=1/140$, $SR_0pprox0.084	imes2.28pprox0.19$ per month at $N=50$, and $pprox0.24$ at $N=275$. That is an annualized IR of about 0.67–0.84, a high bar for a 141-month series.
- **Reading:** a diagnostic, not a test of H4. A low DSR says the realized-path active returns cannot be told apart from the best of $N$ lucky trials. A high one would not overturn the H4 non-rejection, which rests on the CE bands.

## 7. Holdout: the frozen procedure (prereg §7; `evaluation.md` §10)

`config/holdout_freeze.yaml` is committed **before** any holdout byte is read. It holds:
- the code hash; the M5 model with its Phase 3 refit rule; δ = 0.25; P4 (5, 0, on, 20 s); the primary configuration; the S1 spreads; frictions as of the freeze;
- **the reported set: all of P0–P4 at every $C_0$ of the grid.** There is no selection (prereg §7: the headline is the H4 table), so no "best policy" rule is needed or allowed;
- **Layer A on 𝓗:** IC, $R^2_{oos}$, DM vs ridge, as in Phase 3;
- **Layer C on 𝓗:** the single realized 36-month path, 2023-10..2026-09, with $W_T$, fees, spreads, taxes, TWR, MWR, drawdown and TC (this document's §2–§4). Descriptive.

**A step to flag (needs code, not a decision).** Holdout forecasts need the M5 pipeline for origins 2023-09..2026-08. The frozen Phase 3 refit rule, with validation strictly before each test year, is applied unchanged. `targets.parquet` stops at origin 2023-08. So the holdout batch first produces those forecasts and targets, then the simulation. Both happen after the freeze commit, and both are logged.

**The guard.** `guard_daily` refuses holdout dates. The holdout run opens it with an explicit flag that checks the freeze file is committed and unchanged (by hash). The flag is used by one script only.

## 8. Validation and tests

- **TWR:** with no costs and buy-and-hold of one asset, $\prod(1+r_k)$ equals the asset's price ratio, for any flows (Lemma 1); hand-computed cases with fees and a June tax payment.
- **MWR:** with a single flow, $R^{MW}$ equals the closed form $(W_T/f_0)^{12/H}-1$; Proposition 2's bracket always contains the root (`hypothesis`, random non-negative flows); for constant returns and any flows, $R^{MW}=R^{TW}$.
- **Drawdown:** a hand-computed index, plus invariance to contributions.
- **TC:** Lemma 3 (Cholesky = symmetric root) on random SPD matrices; Lemma 2 (bounds, equality case); the §8 example values of `evaluation.md` (0.92 weight correlation, TC 0.97 vs 0.66, active variances 0.20 / 0.44); the dimensional check (invariance to rescaling α).
- **Accounting:** the §5.1 identity and the independent recomputation of $G$ on random paths.
- **Shapley:** efficiency (Proposition 4); symmetry and the null player on synthetic $v$; equality with the one-at-a-time difference when $v$ is additive.
- **PSR/DSR:** the worked example of Bailey & López de Prado (2014); PSR = 0.5 at $\widehat{SR}=SR^*$; DSR ≤ PSR, for $N\ge2$ and $V>0$.
- **Realized path:** the index path is $0..140$; the decision in month $m$ reads origin $m-1$ (the information-set test already used for P1–P4).
- **Simulator hook:** `run_path` gains an optional `record(k, acct, path, day)` callback for §4.3. With the default `None`, every committed result is reproduced bit for bit (test).

## 9. Logging

Before anything is printed:
- one `descriptive` row per (policy, $C_0$) for the realized-path TWR, MWR and drawdown, and per window for the stress table;
- one `diagnostic` row per (policy, $C_0$) for TC, PSR and DSR;
- 3 `secondary` rows for the Shapley decomposition (one per comparison);
- one `trial-count` row with $N$, before DSR.

## 10. Decisions requested

1. **TC benchmark:** cap-weighted industries as primary (P0 proxy, a modeling assumption), and long-only minimum variance as secondary (§4.1).
2. **Realized-path reporting** for TWR, MWR, drawdowns, TC and PSR/DSR, labelled descriptive (§0).
3. **DSR inputs:** $N$ = distinct Phase 6 Layer-C configurations (sensitivity: all 275); $V$ = cross-sectional variance over h3 configurations on the realized path (sensitivity: $1/(T-1)$) (§6).
4. **2008 stress window** on the realized 𝒦 path, labelled in-sample; or omit it (§3).
5. **Shapley decomposition** with 4 new secondary runs (about 13 h), logged; and P2 − P0, P3 − P0 from the same runs (§5.2).
6. **Holdout freeze contents** and the one-flag guard (§7).
7. **No risk-free rate** (no EUR rate in the snapshot); Sharpe reported raw and labelled. The alternative is to add the €STR or EONIA series, which needs a download and permission (§1).

## 11. Batches (each ≤ ~150 lines, with tests)

- **(h4a)** `evaluation/performance.py`: TWR, MWR, drawdown, IR; tests.
- **(h4b)** `evaluation/transfer.py`: TC (Lemma 3), benchmarks, the `run_path` record hook; tests.
- **(h4c)** Accounting decomposition and `evaluation/shapley.py`; tests.
- **(h4d)** `evaluation/sharpe.py`: PSR, DSR, the trial-count script; tests.
- **(h4e)** `scripts/phase6/realized_e.py`: the realized-path runs (𝓔, and 𝒦 for 2008 if approved), TC distribution, PSR/DSR; logged run.
- **(h4f)** The 4 Shapley scenarios (config entries only) and `shapley_e.py`; logged run.
- **(h4g)** Results note for h4.
- **(h4h)** The holdout freeze and guard flag; then the holdout forecasts and run; then the final note.
