# Data-snooping diagnostics: Reality Check, SPA and PBO

> Status: **approved 2026-12-14**: decisions 1–4 of §6. RESEARCH_PLAN.md §1.5 lists White's Reality Check, Hansen's SPA and the probability of backtest overfitting as advanced components. This document specifies them. Nothing here changes a confirmatory result: these are **diagnostics** of the search that produced the reported choices, labelled `purpose = diagnostic` in `experiments/log.csv`. No new data block is opened; the holdout 𝓗 is not used.

## 0. Questions

- **Q-A (forecasts).** Of every forecast signal we scored on 𝒪 = 2000-01 … 2023-09, is the best one better than no forecast once we allow for having looked at all of them? (Reality Check, SPA.)
- **Q-B (policy settings).** When the 2000–2011 calibration picked P3's δ and P4's settings from a grid, how likely is it that the in-sample winner is below the median out of sample? (PBO.)

## 1. Q-A: Reality Check and SPA

### 1.1 Candidate universe (fixed before computing anything)

Every signal whose monthly cross-sectional information coefficient (IC) on 𝒪 was computed in Phases 2–3:
- the 8 characteristics of H1 (`h1_ic.csv`), each **in both directions** (a researcher could have flipped the sign): 16 candidates;
- models M1–M5 (`forecasts.parquet`): 5 candidates.

$|\mathcal U_A|=21$. The 32 `pre_ic`/exploratory rows of Phase 2 use other samples or statistics and are not monthly IC series on 𝒪; they are excluded and listed in the note.

### 1.2 Estimand

For candidate $k$ and month $t\in\mathcal O$, $d_{k,t}=IC_{k,t}$, the Spearman rank correlation across the 49 industries between the signal at $t$ and returns over $t+1$ (exactly as in H1). The benchmark is "no forecast", whose IC is $0$ (M0 is a constant and has no rank IC). With $\mu_k=E[d_{k,t}]$:

$$H_0:\ \max_{k\in\mathcal U_A}\mu_k\le 0\qquad\text{vs.}\qquad H_1:\ \max_k\mu_k>0 .$$

**Modeling assumption:** $\{d_t\}$ is strictly stationary and α-mixing with the moment and mixing conditions of White (2000) and Hansen (2005) (theorem numbers to be checked when the references are verified). The monthly IC has dependence (overlapping characteristic windows), so a block bootstrap is used, never an i.i.d. one.

**A second, loss-based version (models only).** $d_{k,t}=L_{0,t}-L_{k,t}$, with $L$ the cross-sectional mean squared forecast error and benchmark M0. $\mathcal U_{A2}=\{M1,\dots,M5\}$. It complements the model confidence set already reported (`mcs.csv`).

### 1.3 Statistics (Hansen 2005, §2)

- $\bar d_k=\frac1T\sum_t d_{k,t}$, $\hat\omega_k^2$ the bootstrap variance of $\sqrt T\bar d_k$.
- **RC** (White 2000): $T^{RC}=\max_k\sqrt T\,\bar d_k$.
- **SPA** (Hansen 2005): $T^{SPA}=\max\big[\max_k\sqrt T\,\bar d_k/\hat\omega_k,\ 0\big]$ (studentized).
- Recentring for the null distribution, $\hat\mu_k^{c}=\bar d_k\,\mathbb 1\{\sqrt T\,\bar d_k/\hat\omega_k\le-\sqrt{2\log\log T}\}$ (SPA$_c$, "consistent"); also report SPA$_l$ ($\hat\mu^l=\min(\bar d,0)$) and SPA$_u$ ($\hat\mu^u=0$). RC uses $\hat\mu^u=0$.
- Bootstrap: Politis & Romano (1994) stationary bootstrap of the **month index** (the same indices for all $k$, so cross-candidate dependence is kept), $B=10{,}000$, root seed fixed in the script. Mean block length from Politis & White (2004) with the Patton, Politis & White (2009) correction, computed per candidate and taking the median across candidates (Hansen 2005 uses one common length).
- p-value: $\hat p=\frac1B\sum_b\mathbb 1\{T^{*}_b>T\}$, with $T^*_b$ built from $\bar d^*_{k,b}-\bar d_k+\hat\mu_k$.

**Proposition 1 (Hansen 2005, §2–3; cited, not reproved).** Under the assumption above, SPA$_c$ is asymptotically of level α, and its power is at least that of RC. RC can lose power when poor candidates are added; SPA$_c$ is robust to that because of the studentization and the recentring.

**Also reported:** the Romano–Wolf (2005) stepM set of candidates with $\mu_k>0$ at familywise level 5%, from the same bootstrap draws. Which candidate is best is descriptive.

### 1.4 What it does and does not answer

- A rejection says *some* signal beats no forecast on 𝒪 after the search; it does not say which one would have been chosen ex ante.
- It does not test the after-cost value (that is Layer C), and failing to reject is not evidence of no signal.

## 2. Q-B: probability of backtest overfitting (PBO)

### 2.1 Families

The calibration families as logged (`evaluation.md` §6.1): P3 with $N=6$ values of δ; P4 with $N=12$ settings. Selection happened within each family, so PBO is computed per family.

### 2.2 The performance matrix (material choice: decision 3)

PBO needs a $T\times N$ matrix of per-period performance. The calibration ranked settings by CE on bootstrap paths, which has no month index. Proposal:
- Run each setting **once along the realized 𝒦 path** (2000-02 … 2011-12, $T=143$ months), primary configuration, $C_0=€1{,}000$, same seeds and engine as the calibration.
- Record the monthly time-weighted after-cost return $r_{n,t}$ (fees and spread inside; taxes when paid, so the return is after tax as realized).
- Score any subset of months $J$ by the CE-consistent growth rate
$$g_n(J)=\overline{\log(1+r_{n,\cdot})}_J-\tfrac{\gamma-1}{2}\,\widehat{\operatorname{Var}}_J\!\big[\log(1+r_{n,\cdot})\big],\qquad\gamma=5.$$
  **Approximation:** $g$ is the per-month log CE of a CRRA(γ) investor holding a lognormal i.i.d. growth process; it ranks settings as CE does only under that approximation (stated as a limitation).

### 2.3 CSCV (Bailey, Borwein, López de Prado & Zhu 2017, §3)

1. Split the 143 months into $S=16$ contiguous blocks (sizes 8 or 9; the last block absorbs the remainder).
2. For each of the $\binom{16}{8}=12{,}870$ ways to choose 8 blocks as in-sample $J$ (the rest, $\bar J$, out of sample):
   - $n^*=\arg\max_n g_n(J)$;
   - $\bar\omega=\operatorname{rank}(g_{n^*}(\bar J))/(N+1)$ among the $N$ out-of-sample scores (rank 1 = worst);
   - $\lambda=\log\frac{\bar\omega}{1-\bar\omega}$.
3. $\widehat{PBO}=\#\{\lambda\le 0\}/12{,}870$. Also report the distribution of $\lambda$, the IS–OOS degradation regression and the probability of OOS loss, as in BBLZ §4.

**Proposition 2 (null calibration).** Let the columns of the performance matrix be exchangeable, and let in-sample and out-of-sample scores be independent. Then for even $N$, $PBO=1/2$.
*Proof.* Conditional on the in-sample scores, the OOS scores are still exchangeable (independence), so the OOS rank of the column $n^*$, which is a function of the in-sample scores only, is uniform on $\{1,\dots,N\}$ (ties have probability 0 for continuous scores). $\lambda\le0\iff\bar\omega\le\tfrac12\iff\operatorname{rank}\le\tfrac{N+1}{2}$, which for even $N$ holds for $N/2$ of the $N$ ranks. ∎
**Counterexample to independence:** contiguous monthly blocks are dependent across their boundaries, so with autocorrelated returns the null PBO is only approximately 1/2. The simulation in §3 measures how far.

**Interpretation.** PBO near 0: the in-sample winner tends to stay good; near 1/2: selection is no better than chance; above 1/2: the selection is overfit. With $N=6$ the statistic is coarse (ranks in steps of 1/7).

### 2.4 Leakage

The realized-path runs use only 𝒦, which was the calibration block, so no new information enters the frozen choices. Forecasts for each month are the M5 forecasts already made with data up to that month (Phase 3 timing). 𝓔 and 𝓗 are not touched.

## 3. Validation on simulated data

- **RC/SPA size.** $K=21$ candidates, $T=285$, AR(1) with φ = 0.3, cross-correlation 0.5, all means 0. 1,000 replications: rejection rate at 5% for RC and SPA$_c$ must be ≤ 6.4% (binomial 99% upper bound around 5%).
- **RC/SPA power.** One candidate with mean $0.2\,\sigma$: rejection rate rises with $T\in\{120,285,600\}$, and SPA$_c$ ≥ RC when 15 of the others have mean $-0.2\sigma$ (Hansen's power argument).
- **PBO null.** i.i.d. N(0,1) returns, $N\in\{6,12\}$: $\widehat{PBO}$ within $0.5\pm0.05$ (Monte Carlo mean over 200 replications); with AR(1) φ = 0.3, report the deviation.
- **PBO with skill.** One column with mean $+0.3\sigma$: $\widehat{PBO}$ falls towards 0 as $T$ grows.
- **Unit tests:** the $\binom{16}{8}$ count and block split; the rank-to-λ map, including ties; the recentring rule; identical bootstrap indices across candidates; $g$ against a hand-computed case.

## 4. Outputs

- `experiments/snooping/spa.yaml` (both versions, all three SPA p-values, RC, stepM set, block length).
- `experiments/snooping/pbo.yaml` (per family: PBO, the λ quantiles, degradation slope).
- `docs/results/data_snooping.md`, with what the results do and do not justify, and one line in the model-validation document §5.

## 5. References

- White, H. (2000). A reality check for data snooping. *Econometrica* 68(5), 1097–1126.
- Hansen, P. R. (2005). A test for superior predictive ability. *JBES* 23(4), 365–380.
- Romano, J. P. & Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica* 73(4), 1237–1282.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *JASA* 89(428), 1303–1313.
- Politis, D. N. & White, H. (2004), *Econometric Reviews* 23(1), 53–70; correction by Patton, Politis & White (2009), *Econometric Reviews* 28(4), 372–375.
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance* 20(4), 39–69.

All six to be checked against Crossref before the results note, as for the paper's bibliography.

**To study more deeply:** Hansen (2005) §2–3, for why studentizing and recentring fix RC's power problem; BBLZ (2017) §3–4 for CSCV, and why PBO is about the *selection procedure*, not any one strategy.

## 6. Decisions requested

1. **Approve the two questions and the scope** (diagnostic only; no new data; holdout untouched).
2. **Universe 𝒰_A:** the 8 characteristics in both signs plus M1–M5 (21). **Recommended.** Alternative: models only.
3. **PBO performance matrix:** realized-path monthly returns on 𝒦 scored by $g$ (§2.2). **Recommended**, with the CE-mismatch stated. Alternative: skip PBO for P4 (12 settings but only 20 calibration paths; the realized-path runs need the MIQP solver, about 12 × 143 solves).
4. **Implementation:** write RC/SPA/stepM and CSCV ourselves (about 200 lines, tested against §3), with no new dependency. **Recommended.** Alternative: add `arch` (a download) and use its SPA for a cross-check.

## 7. Batches

- (s1) Stationary-bootstrap indices with the Politis–White block length; RC and SPA$_{l,c,u}$; stepM. Tests and the §3 size/power simulations.
- (s2) CSCV and PBO; the null and skill simulations.
- (s3) Realized-path runner on 𝒦 for the two families; the run; logging.
- (s4) Q-A run; results note; one line in `model_validation.md`.

## 8. Validation log (s1, 2026-12-14)

- **Bug found and fixed before any real-data run:** with every $t_k<0$, $T^{SPA}=0$ and most recentred draws are exactly 0, so the strict "$T^*>T$" of §1.3 rejected for *negative* performance. The p-value is now $\frac1B\sum_b\mathbb 1\{T^*_b\ge T\}$ (identical for $T>0$, where ties have probability 0). Regression test added.
- **Size, after the fix** (rejection at 5%; 300–400 replications, so ±1.5–2 points):

| Design | RC | SPA$_c$ |
|---|---|---|
| i.i.d., $K=21$, block 1 | 5.3% | 6.7% |
| i.i.d., $K=1$ | 5.0% | 5.0% |
| AR(1) 0.3, $K=1$, data-driven block | 6.0% | 6.0% |
| AR(1) 0.0, cross-corr 0.5, $K=21$ | 6.5% | 7.0% |
| AR(1) 0.3, cross-corr 0.5, $K=21$, data-driven block ($T=285$) | 8.7–10% | 10.7–13.5% |
| same, $T=1{,}000$ | 8.7% | 9.7% |

- **The §3 acceptance check (≤ 6.4% with AR(1) 0.3 and $K=21$) fails.** Mechanism (*approximation*): at the automatic block length the stationary bootstrap's variance of a mean is about 0.85 of the long-run variance for AR(1) 0.3 (it weights lag $k$ by $\approx(1-1/b)^{|k|}$), so bootstrap s.d. ≈ 0.92 of the truth. For one candidate this moves a 5% test to about 6.5%; the maximum over 21 candidates sits far in the tail, where the same shrinkage gives about 10%. Not a coding error: the single-candidate and i.i.d. cases are at nominal level.
- **Status: awaiting a decision** (§9). No real-data statistic has been computed.

## 9. Decision requested (s1 validation)

Options, none chosen yet:
1. **Calibrate the size to the data (recommended):** estimate the AR(1) coefficient and cross-correlation of the actual $d_{k,t}$ (as the block-length rule already does), re-run the size simulation at those values, and report the measured size next to every p-value. If the measured size is above 6.4%, report the p-values as "anti-conservative by the measured amount" rather than as tests at 5%.
2. **Variance correction:** rescale each candidate's bootstrap draws to a HAC long-run variance (keeping the shared indices, so the cross-dependence is kept), then re-validate. A new procedure, which needs its own validation.
3. **Report as is,** with the table above as the caveat.

**Decision (2026-12-14): option 1, "Calibrate to the data".** Procedure, fixed before any real-data statistic is computed:
1. Build $d$ for both versions (§1.2). The calibration uses only the **dependence** of $d$, never its means: for each base series (the 8 characteristics and M1–M5 for the IC version, 13 series; M1–M5 for the loss version) the lag-1 autocorrelation $\hat\phi_k$, the standard deviation, and the correlation matrix $\hat R$ of the AR(1) residuals. The 8 sign-flipped candidates are exact negatives of their base series, as in the data.
2. Simulate 1,000 null panels (all means 0) of length $T$ from that Gaussian VAR(1) with diagonal $\hat\phi$, innovation correlation $\hat R$ (Cholesky; a $10^{-10}$ ridge if needed) and burn-in 100; run exactly the real-data procedure (data-driven block, $B=999$) on each.
3. Report for RC, SPA$_c$ and the loss version: the **measured size** at nominal 5% (with its binomial 95% interval), and the **size-adjusted level** $\alpha^*$ = the 5% quantile of the simulated p-values. A real-data rejection is reported at the 5% level only if $\hat p<\alpha^*$; $\hat p<0.05$ alone is reported as "nominal only".
4. Root seed 20261214; the size results are logged before the real-data statistics are computed.

**Routine conventions found while building $d$ (2026-12-14):** (i) M4 (elastic net) forecasts are constant across industries in 84 months (first written as 36 months of 2005–2007; corrected 2026-12-16, D-014: an exact sd = 0 test missed 48 months with rounding differences), where the rank IC is undefined; a constant forecast ranks nothing, so its IC is set to 0, the benchmark's value, rather than dropping those months for every candidate. (ii) The common sample is 2000-01 … 2023-08, $T=284$ (the last 𝒪 month has no next-month return), as in H1.
