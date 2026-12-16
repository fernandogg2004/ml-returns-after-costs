# H3: Deep sequence models for monthly industry volatility, specification

> Status: **approved 2026-12-14** (GARCH-N benchmark, ε = 0.0157, PyTorch CPU extra, §4 protocol, 1980–1999 development); pre-registration amendment A-1.
> Implements the H3 amendment that `preregistration.md` §6 requires **before any deep model is
> evaluated**. Nothing below has been run; no deep-model forecast exists on any sample.

---

## 0. Purpose and what it can and cannot show

**Question.** Do LSTM and TCN forecasts of next-month industry variance have a different expected
QLIKE loss from the registered GARCH/HAR benchmarks, and, if not, can their accuracy be called
*equivalent* within a pre-set margin?

- **Can show:** a difference in out-of-sample forecast accuracy on 𝒪 (2000-01 → 2023-08, 284
  forecast months, 49 industries), with a registered test and multiplicity control; or
  equivalence within ε by TOST.
- **Cannot show:** that the portfolio results change. Volatility forecasts do not enter w\*
  (Σ̂ is the 60-month Ledoit–Wolf matrix, `risk_models.md` §4); they enter the Kelly benchmark
  and the VaR backtests only. Any economic reading goes through Proposition 2 below and is an
  **approximation**, not a utility result.
- **Sample caveat (disclosed).** The EWMA/GARCH/HAR losses on 𝒪 were computed and reported in
  Phase 4 (descriptive). The deep models have never been run on 𝒪. Every choice below is fixed
  without looking at any deep forecast on 𝒪; the benchmark is the one registered as primary
  *before* Phase 4 (GARCH-N), not the Phase 4 winner (GARCH-t, MCS p = 1.0).

## 1. Notation, target, information set

Same as `risk_models.md` §2: USD daily returns of industry $i$, demeaned with the trailing
252-day mean, $\varepsilon_{i,d}$; target $RV_{i,t+1}=\sum_{d\in t+1}\varepsilon_{i,d}^2$
(decimal² per month, ≥ 15 days).

- **Information set at origin $t$:** daily returns up to the last trading day of month $t$, and
  $n_{t+1}$ (the number of trading days of $t+1$, a calendar fact). Nothing dated after month $t$.
- **Forecast:** $h_{i,t+1\mid t}>0$, the conditional variance of month $t+1$.
- **Loss:** $L(RV,h)=RV/h-\ln(RV/h)-1$ (QLIKE), as in Phase 4. Per month,
  $\bar L^m_t=\frac1{|I_t|}\sum_{i\in I_t}L(RV_{i,t+1},h^m_{i,t+1\mid t})$, where $I_t$ is the set of
  industries with a forecast from **every** model being compared and a valid $RV$ (common sample).

## 2. The estimand and the registered tests (the amendment)

**Estimand.** For deep model $m\in\{\text{LSTM},\text{TCN}\}$ and benchmark $b$:
$$\delta_{m,b}=\mathbb E\big[\bar L^m_t-\bar L^b_t\big],\qquad t\in\mathcal O .$$
$\delta<0$: the deep model has lower expected QLIKE (better).

**Test 1, difference (DM).** $d_t=\bar L^m_t-\bar L^b_t$; $t$-statistic with Newey–West
variance, lag $\lfloor4(T/100)^{2/9}\rfloor$ (pre-registration §6), two-sided, α = 0.05; fixed-b
critical values as robustness. Implemented by the existing `inference.hac_mean_test`.

**Test 2, equivalence (TOST, Schuirmann 1987).** $H_0:|\delta|\ge\varepsilon$ vs
$H_1:|\delta|<\varepsilon$. Reject (claim equivalence) iff both one-sided HAC tests reject at
α = 0.05, i.e. iff the 90% HAC interval for $\delta$ lies inside $(-\varepsilon,\varepsilon)$.

**Family and multiplicity.** Comparisons $\{\text{LSTM},\text{TCN}\}\times\mathcal B$. Holm at
family level 0.05, applied **separately** to the DM family and to the TOST family (they answer
different questions; a pair can be neither different nor equivalent: inconclusive).

**Decision 1, the benchmark set $\mathcal B$:**
- **(a) recommended:** $\mathcal B=\{\text{GARCH-N}\}$ (the GARCH registered as primary in
  `risk_models.md` §2, before any result), 2 comparisons. HAR and GARCH-t are reported
  descriptively. *Reason:* the Phase 4 HAR, as specified, floors fitted variances at 10⁻⁶, and its
  QLIKE on 𝒪 (14.3, against 0.26 for GARCH-N) is dominated by a few floored months. A deep
  model would beat it almost surely; that test would be uninformative. This reason was seen on 𝒪
  and is disclosed as such.
- **(b):** $\mathcal B=\{\text{GARCH-N},\text{HAR}\}$, the literal "GARCH/HAR" of the
  pre-registration, 4 comparisons with Holm.

**Statement in words, for the paper:** "H3 is rejected for model m if its DM test rejects after
Holm; equivalence is claimed only if its TOST rejects after Holm; otherwise the comparison is
inconclusive. Failure to reject the DM null is not evidence of equal accuracy."

## 3. The equivalence margin ε (derivation)

> **Proposition 1 (QLIKE cost of a proportional variance error).** Let $\mathbb E[RV\mid\mathcal F]=\sigma^2$
> and $h=\sigma^2(1+\kappa)$ with $\kappa>-1$ known at $t$. Then
> $$\mathbb E[L(RV,h)\mid\mathcal F]-\mathbb E[L(RV,\sigma^2)\mid\mathcal F]=f(\kappa):=\frac1{1+\kappa}-1+\ln(1+\kappa)=\tfrac12\kappa^2+O(\kappa^3).$$
> *Proof.* $\mathbb E[L(RV,h)\mid\mathcal F]=\sigma^2/h-\mathbb E[\ln RV\mid\mathcal F]+\ln h-1$; subtract the
> same at $h=\sigma^2$; $\ln h-\ln\sigma^2=\ln(1+\kappa)$. Taylor expansion of $f$ at 0:
> $f(0)=f'(0)=0$, $f''(0)=1$. ∎ No distributional assumption on $RV$ beyond the conditional mean
> (the D-G3 approximation of Phase 4). It holds per industry-month, hence for $\bar L_t$ when
> $\kappa$ is common, and as $\mathbb E f(\kappa_{i,t})$ in general.

> **Proposition 2 (economic reading, approximation).** For a mean–variance investor with
> $\max_w \mu^\top w-\frac\gamma2 w^\top\Sigma w$ (unconstrained), using $\Sigma(1+\kappa)$ gives
> $w=w^*/(1+\kappa)$ and a certainty-equivalent loss of $\big(\kappa/(1+\kappa)\big)^2$ of the
> optimal CE. *Proof:* substitute; $CE(w^*/(1+\kappa))=CE^*\,[2/(1+\kappa)-1/(1+\kappa)^2]$. ∎
> *Validity:* a common proportional error, no constraints, no costs. In this project Σ̂ does not
> come from these forecasts, so this is only a scale for "how much does κ matter".

| κ (variance error) | ≈ vol error | ε = f(κ) | CE loss (Prop. 2) |
|---|---|---|---|
| 10% | 4.9% | 0.0044 | 0.8% |
| **20%** | **9.5%** | **0.0157** | **2.8%** |
| 30% | 14% | 0.0316 | 5.3% |

**Decision 2, ε:**
- **(a) recommended: ε = f(0.2) = 0.0157.** A 20% variance (≈ 10% volatility) error is a common
  practitioner tolerance, it is below the EWMA–GARCH-N gap Phase 4 already found distinguishable
  (0.021), and TOST can reach it. 
- **(b): ε = f(0.1) = 0.0044.** Stricter, but probably unattainable: TOST needs
  $|\hat\delta|+1.645\,SE<\varepsilon$, i.e. $SE<0.0027$ even at $\hat\delta=0$. In Phase 4 the HAC
  standard errors of loss differences on 𝒪 were 0.0023 (GARCH-N vs GARCH-t, near-identical
  models) and 0.011 (EWMA vs GARCH-N).
- **Power (approximation, stated before running).** With ε = 0.0157 and an SE between 0.003 and
  0.01, TOST concludes equivalence at $\hat\delta=0$ only if SE < 0.0095. If the deep forecasts
  differ from GARCH as much as EWMA does (SE ≈ 0.011), neither test may reject: the planned
  report then says "inconclusive", with the interval.

## 4. The models (fixed now)

Both are **global**: one network per annual refit, shared by the 49 industries (5,880 training
samples per 10-year window instead of 120 per industry). Both are scale-equivariant by
construction:

- **Input for $(i,t)$:** the last $L=126$ trading days (≈ 6 months) of
  $z_{i,d}=\varepsilon_{i,d}/s_{i,t}$ and $|z_{i,d}|$, where $s^2_{i,t}$ is the mean of
  $\varepsilon^2_{i,d}$ over the 252 days ending at $t$ (known at $t$).
- **Output:** $h_{i,t+1\mid t}=n_{t+1}\,s_{i,t}^2\,\exp(g_\theta(z))$, $g$ clipped to $[-5,5]$.
  Hence multiplying all returns by $c$ multiplies $h$ by $c^2$ (V3 below).

| | LSTM (Hochreiter & Schmidhuber 1997) | TCN (Bai, Kolter & Koltun 2018) |
|---|---|---|
| Body | 1 layer, hidden size H | residual blocks of two causal 1-D convolutions (as in Bai et al. 2018), kernel 3, dilations 1, 2, 4, 8, 16, 32 (receptive field 253 ≥ L), H channels, ReLU |
| Head | last hidden state → linear → $g$ | last time step → linear → $g$ |
| Parameters (H = 16 / 32) | 1,297 / 4,641 | 8,801 / 34,497 |

**Training (per refit year $Y$, every January, as GARCH):**
- Training origins: target months in $[Y-10, Y-2)$; validation: target months in $[Y-2, Y)$.
  Every training target precedes every validation target, and every validation target precedes
  the test year (purge = 1 month, the label horizon; inputs may overlap, labels may not).
- Loss: QLIKE on $(RV_{i,t+1},h)$, the evaluation loss (consistent for the conditional variance,
  Patton 2011). Adam, learning rate 10⁻³, batch 256, gradient clipping at norm 1, at most
  200 epochs, early stopping on validation QLIKE with patience 20 (best epoch kept).
- Hyperparameter grid, selected on validation QLIKE only: H ∈ {16, 32}. Nothing else is tuned.
- **Ensemble:** 5 seeds per refit; forecast = geometric mean of the 5 $h$ (mean of $g$).
- Test: origins with target months in year $Y$ (Dec $Y-1$ … Nov $Y$).
- 24 refits for 𝒪 (test years 2000–2023, the last truncated at 2023-08).

**Determinism.** CPU only, `torch.use_deterministic_algorithms(True)`, fixed seeds, one
thread; versions, seeds and hardware recorded per run. Two runs must give
identical forecasts (V4).

**Decision 3, dependency:** PyTorch (CPU wheel, ≈ 200 MB download) added to `pyproject.toml`
as an optional `deep` extra, so the core install and CI are unchanged except for one CI job
that installs the extra. Alternative: write the LSTM and TCN in NumPy with hand-coded
backpropagation (no download, slower, more code to review; gradient checks required).
*Implementation note (routine):* an optional extra is removed by every plain `uv run` sync, so
torch is a uv dependency group `deep` in `default-groups` instead: still outside the package's
own dependencies, from the CPU index `download.pytorch.org/whl/cpu`, installed for development,
hooks and CI (torch 2.15.0+cpu).
*Implementation note (routine, 2026-12-14):* the TCN row first said one convolution per block (receptive field 127) while its parameter counts assumed two; the code follows Bai et al. (two per block), and the row now gives the exact counts from `tests/risk/test_deep_models.py`. Fixed before any run.

## 5. Validation before any real-data result

Identifiable quantity: the conditional variance function $h_{t+1\mid t}$, not network weights.

1. **V1 Causality.** Changing any return dated after month $t$ leaves $h_{i,t+1\mid t}$ unchanged
   (both models; catches non-causal padding in the TCN). Unit test.
2. **V2 Recovery on simulated data.** A 49-series panel of daily GARCH(1,1) returns
   ($\alpha,\beta$ = 0.08, 0.90, Gaussian and $t_6$), trained with the protocol of §4 on 2, 5 and
   10 years. Report the excess QLIKE over the oracle (true $h$) for LSTM, TCN and GARCH-N QMLE.
   **Acceptance:** the deep excess falls with sample size and is below ε at 10 years.
   Repeated on a HAR-generated panel, where GARCH is misspecified.
   *Result (2026-12-14, `experiments/h3/sim_recovery.csv`, one simulated panel per process,
   test 1995–1999, 2,940 industry-months):* excess QLIKE over the oracle.

   | Process | N | GARCH-N | LSTM | TCN |
   |---|---|---|---|---|
   | GARCH, Gaussian | 2 / 5 / 10 | 0.022 / 0.010 / 0.004 | 0.016 / 0.014 / **0.012** | 0.023 / 0.017 / **0.014** |
   | GARCH, t₆ | 2 / 5 / 10 | 0.031 / 0.015 / 0.003 | 0.028 / 0.023 / 0.020 | 0.046 / 0.028 / 0.024 |
   | HARCH | 2 / 5 / 10 | 0.066 / 0.021 / 0.012 | 0.045 / 0.030 / 0.025 | 0.046 / 0.031 / 0.028 |

   **Part 1 met:** the deep excess falls with N in all six series. **Part 2 met only on the
   Gaussian panel:** at N = 10 both deep models are within ε = 0.0157 there, but not with t₆
   innovations (0.020, 0.024) or on the HARCH panel (0.025, 0.028). GARCH-N QMLE is closer to
   the oracle than both deep models at N ≥ 5 in every process, including HARCH, where it is
   misspecified. Reading: at the registered training size (8 + 2 years × 49 industries) the
   networks have not converged to the conditional variance; estimation error, not
   misspecification, dominates. **Decision:** the registered
   models and protocol are kept unchanged; V2 is reported next to the H3 verdicts as a
   pre-run expectation that the deep models are likely to lose to GARCH-N or be
   inconclusive. No real-data run had been made at the time of the decision.
3. **V3 Scale equivariance:** returns × c ⇒ h × c², exactly up to floating point.
4. **V4 Determinism:** two runs, identical forecasts.
5. **V5 Loss and gradients:** QLIKE implementation against hand values; autograd gradient
   against finite differences.
6. **V6 TOST size:** on simulated AR(1) loss differences with mean exactly ±ε, rejection rate
   ≤ 5% (Holm family of 2 included); power curve reported.
   *Result (2026-12-14, `tests/evaluation/test_inference.py`):* at T = 284 with AR(1)
   coefficient 0.3 the boundary rejection rate is **6.6%** with normal critical values and
   **6.3%** with fixed-b (lag 5, critical value 1.671), 2,000 replications (MC s.e. 0.5 pp).
   The excess is the small-sample downward bias of the Newey–West variance under
   autocorrelation, which also affects the DM test. Not corrected (the registered test is
   kept); the size at the real loss differences' own lag-1 autocorrelation will be measured
   by the same simulation and reported next to the H3 verdicts.
7. **V7 Development run on pre-𝒪 data.** Test years 1980–1999 (daily data start in 1965):
   the full pipeline runs, no NaN, losses in the GARCH range. **This is where engineering bugs
   are fixed. After the first 𝒪 run nothing changes without a logged deviation.**

   **V7 result (2026-12-15, accepted, no code change needed):** 240 origins (1979-12..1999-11),
   11,704 common pairs, 2.9 h on 10 workers. No NaN in either deep model (HAR has 56 floored/NaN
   pairs, as in Phase 4). Mean QLIKE: GARCH-N 0.305, LSTM 0.301, TCN 0.306, GARCH-t 0.297,
   EWMA 0.331. Validation chose H=16 in 16/20 years (LSTM) and 11/20 (TCN). Development DM/TOST
   (not a test of H3): both inconclusive, HAC SE 0.020 (LSTM) and 0.015 (TCN), about the size of
   the ε=0.0157 margin, so an "equivalent" verdict on 𝒪 is unlikely unless 𝒪's dispersion is lower.
   Outputs: `experiments/h3/*_dev.*`; log rows `7daade81c93d`, `303f3eb6ec2e`.

## 6. Reporting

- Per model: mean QLIKE and MSE on 𝒪 for EWMA, GARCH-N, GARCH-t, HAR, LSTM, TCN (common sample).
- H3 table: $\hat\delta$, HAC SE, DM p (raw and Holm), 90% interval, TOST p (raw and Holm),
  verdict (better / worse / equivalent / inconclusive).
- MCS over all six (descriptive), loss by year, and the deep models' share of months won.
- Every run appended to `experiments/log.csv` before results are read.
- The live record is not used here (its months enter nothing until a separate amendment).

## 7. Literature

- Patton (2011), *J. Econometrics*: robust loss functions for volatility (QLIKE).
- Diebold & Mariano (1995); Newey & West (1987); Kiefer & Vogelsang (2005) for fixed-b.
- Schuirmann (1987) for TOST; Lakens (2017) for margin-setting practice.
- Hochreiter & Schmidhuber (1997) LSTM; Bai, Kolter & Koltun (2018) TCN.
- Corsi (2009) HAR-RV; Hansen, Lunde & Nason (2011) MCS.
- Applied: Bucci (2020, *J. Financial Econometrics*) and Christensen, Siggaard & Veliyev (2023,
  *J. Financial Econometrics*) on ML for realized volatility (**to verify before citing**).

**Study more deeply:** QLIKE's robustness (Patton 2011, §2); TOST and margin choice; why global
models help in short panels; LSTM gating (Goodfellow et al., *Deep Learning*, ch. 10).

## 8. Decisions requested

1. **Benchmarks:** (a) GARCH-N only, 2 comparisons (recommended), or (b) GARCH-N and HAR, 4.
2. **Margin:** (a) ε = 0.0157, a 20% variance error (recommended), or (b) ε = 0.0044, 10%.
3. **Dependency:** PyTorch CPU as an optional extra (≈ 200 MB download), or NumPy by hand.
4. **Models and protocol** as in §4 (L = 126, H ∈ {16, 32}, 5 seeds, annual refit, 10-year
   window with 2-year validation).
5. **Development sample** 1980–1999 for engineering, with 𝒪 untouched until the amendment is
   committed to `preregistration.md` and the code is frozen.
