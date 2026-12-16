# Phase 4: Risk models, specification

**Status:** approved 2026-11-20: option A (USD risk inputs, registered 60-month LW window), GARCH rolling 10y daily with annual refit (N primary, t robustness), VaR target = market, scipy declared.
**Implements:** `RESEARCH_PLAN.md` §6 (core only), within pre-registration §3:
- EWMA, GARCH(1,1) and HAR-RV for each industry's monthly volatility
- Ledoit–Wolf with the **scaled-identity target, on 60 months**
- the core volatility comparison is **descriptive**; H3 (deep models) waits for an amendment

**Role in the project:**
- $\hat\Sigma_{t}$ enters the mean–variance target $w^*$ of policies P1–P4.
- Volatility forecasts enter the Kelly benchmark and the VaR/ES backtests.
- Risk models are inputs to decisions. Utility is always evaluated on simulated EUR wealth, never on these forecasts.

---

## 1. Currency of the risk inputs ⚠️ (decision)

EUR returns exist only from 1999-02. A 60-month EUR window is therefore unavailable for test months before 2004. Two options:

**A (proposed): USD returns** for all risk inputs. Long history; consistent with the features (data-layer Lemma A). Justified by:

> **Proposition 1 (common-currency risk under full investment).** Let $r^{EUR}_i=(1+r_i)(1+x)-1$, with $x$ the FX return. To first order, $r^{EUR}_i\approx r_i+x$, so $\Sigma^{EUR}\approx\Sigma+\sigma_x^2\mathbf 1\mathbf 1^\top+a\mathbf 1^\top+\mathbf 1a^\top$, where $a_i=\mathrm{Cov}(r_i,x)$. For any $w$ with $\mathbf 1^\top w=1$:
> $$w^\top\Sigma^{EUR}w=w^\top\Sigma w+\sigma_x^2+2a^\top w.$$
> - The term $\sigma_x^2$ is a constant. It does **not** change $\arg\max_w\,\hat\mu^\top w-\tfrac\gamma2w^\top\Sigma w$ over the budget simplex.
> - The term $2a^\top w$ is linear in $w$ and acts like a shift $\hat\mu\to\hat\mu-\gamma a$. It changes the optimum unless $a\propto\mathbf 1$.
> - *Proof:* expand the quadratic form and use $\mathbf 1^\top w=1$. ∎

  *Approximation:* the USD-based $w^*$ ignores the industry-specific FX covariance $a$ and the second-order term $r_ix$. **Validation:** for 2004–2023, where both are available, compute $w^*$ under USD and EUR covariance and report the mean $\|w^*_{USD}-w^*_{EUR}\|_1$ and the CE impact in Phase 6.

**B:** EUR daily returns (from 1999), with windows in days rather than 60 months. This departs from the registered "60 months" and needs a deviation.

## 2. Volatility models (per industry; target = next-month variance)

**Notation:** daily (USD) returns $\varepsilon_d$ of industry $i$, demeaned with the trailing mean. Month $t+1$ has $n_{t+1}$ trading days.

**Target (realized variance):** $RV_{t+1}=\sum_{d\in t+1}\varepsilon_d^2$, an unbiased but noisy proxy for the conditional monthly variance.

| Model | Specification | Monthly forecast $h_{t+1\mid t}$ |
|---|---|---|
| EWMA | $\sigma^2_{d+1}=\lambda\sigma^2_d+(1-\lambda)\varepsilon_d^2$, with $\lambda=0.94$ (RiskMetrics daily; fixed, not estimated) | $n_{t+1}\,\sigma^2_{d_t+1}$ (flat term structure) |
| GARCH(1,1) | $\sigma_d^2=\omega+\alpha\varepsilon_{d-1}^2+\beta\sigma_{d-1}^2$, with $\omega>0$, $\alpha,\beta\ge0$, $\alpha+\beta<1$ | $\sum_{h=1}^{n_{t+1}}\mathbb E_t\sigma^2_{d_t+h}$ (see D-G3) |
| HAR-RV (monthly) | $RV_{t+1}=b_0+b_1RV_t+b_2\overline{RV}_{t-2:t}+b_3\overline{RV}_{t-11:t}+u$, by OLS (`lstsq`) on a rolling 120 months; fitted values floored at a small positive value | fitted value |

**GARCH estimation:**
- Gaussian QMLE (primary) and Student-$t$ MLE (robustness).
- Rolling **10-year daily window (~2,520 obs)**, refitted every January, as in Phase 3. The parameters are held fixed within the year, and the filter is updated daily.
- Optimizer: L-BFGS-B on an unconstrained reparameterization, with $\alpha+\beta<1$ enforced via $(\alpha,\beta)=s\cdot(\text{softmax share}),\ s=\text{logistic}(\cdot)$.
- Failure to converge falls back to EWMA for that industry-year. Every fallback is logged.

## 3. Derivations (to be written in full in the derivations note)

- **D-G1. Log-likelihoods.** Gaussian: $\ell=-\tfrac12\sum_d[\ln2\pi+\ln\sigma_d^2+\varepsilon_d^2/\sigma_d^2]$. Student-$t$ with $\nu>2$, standardized to unit variance:
  $$\ell_d=\ln\Gamma\big(\tfrac{\nu+1}2\big)-\ln\Gamma\big(\tfrac\nu2\big)-\tfrac12\ln(\pi(\nu-2)\sigma_d^2)-\tfrac{\nu+1}2\ln\Big(1+\frac{\varepsilon_d^2}{(\nu-2)\sigma_d^2}\Big).$$
- **D-G2. Stationarity.** Covariance stationarity holds iff $\alpha+\beta<1$, and then $\mathbb E\varepsilon^2=\omega/(1-\alpha-\beta)$. Proof by taking expectations of the recursion. *Strict* stationarity needs only $\mathbb E\ln(\alpha z^2+\beta)<0$ (Nelson 1990). These are different conditions and are kept separate.
- **D-G3. Multi-step aggregation.** $\mathbb E_t\sigma^2_{d+h}=\bar\sigma^2+(\alpha+\beta)^{h-1}(\sigma^2_{d+1}-\bar\sigma^2)$, with $\bar\sigma^2=\omega/(1-\alpha-\beta)$. Summed over $h=1..n$, this has a closed geometric form.
- **D-LW. Ledoit–Wolf intensity** (2004, *JMVA*). Target $F=\hat m I$ with $\hat m=\mathrm{tr}(S)/p$, and estimator $\hat\Sigma=\hat\delta F+(1-\hat\delta)S$. The intensity minimizing expected Frobenius loss is $\delta^*=\frac{\mathbb E\|S-\Sigma\|_F^2}{\mathbb E\|S-F\|_F^2}$, estimated consistently as $\hat\delta=\min\big(\hat b^2/\hat d^2,1\big)$, where:
  - $\hat d^2=\|S-\hat mI\|_F^2/p$
  - $\hat b^2=\min\big(\frac{1}{n^2}\sum_t\|x_tx_t^\top-S\|_F^2/p,\ \hat d^2\big)$

  The full derivation follows LW 2004, Lemmas 3.2–3.3 and Theorem 3.1, under their assumptions: $p/n$ bounded and finite fourth moments.
- **D-V. Backtests.**
  - **Kupiec POF:** $LR_{uc}=-2\ln\frac{(1-p)^{T-x}p^x}{(1-\hat\pi)^{T-x}\hat\pi^x}\to\chi^2_1$.
  - **Christoffersen independence:** a Markov-chain likelihood ratio with transition probabilities $\pi_{01},\pi_{11}$ against $\pi$: $LR_{ind}\to\chi^2_1$; $LR_{cc}=LR_{uc}+LR_{ind}\to\chi^2_2$.
  - With about 284 months and 99% VaR, about 3 exceptions are expected. Power is very low, and this is reported as such.

## 4. Covariance

- **Definition:** $\hat\Sigma_t$ = Ledoit–Wolf (identity target) on the **60 monthly returns** $t-59..t$, demeaned. It is in decimal per month, $49\times49$.
- **Conditioning report** for every $t$: eigenvalue spectrum, condition number $\kappa(\hat\Sigma_t)$, and $\hat\delta_t$. No inverse of $\hat\Sigma$ is ever formed. Optimizers use Cholesky factors or solve.
- **Diagnostic, not a hypothesis:** out-of-sample, the minimum-variance portfolio built from $\hat\Sigma_t$ should have lower realized variance than one built from the sample covariance $S_t$, if LW shrinkage helps here.

## 5. Evaluation (descriptive, pre-registration §6)

- **Sample 𝒪:** forecast months 2000-01 → 2023-08.
- **Losses:** QLIKE, $L=RV/h-\ln(RV/h)-1$, and MSE on variance, both robust to the noisy proxy (Patton 2011).
- **Comparisons:** pairwise DM (two-sided, HAC) on cross-industry average losses, and MCS across {EWMA, GARCH-N, GARCH-t, HAR}. Reported **descriptively**: no confirmatory claim, and no equivalence claim (no margin; H3 is deferred).
- **VaR/ES:**
  - Primary series: the market portfolio `_MKT`, monthly **USD** return, at 95% and 99%, using normal and $t$ quantiles of the USD GARCH monthly forecast.
  - *Amended at implementation (2026-11-20, user-approved).* The approved text said EUR from 1999-02. A 10-year EUR daily GARCH window does not exist before 2009, and option A puts all risk models in USD, so the backtest evaluates the USD forecasts on the USD series they forecast. EUR-level risk of the policies' own portfolios is assessed in Phase 6.
  - Kupiec and Christoffersen tests.
  - ES backtests (Acerbi–Székely) are advanced track only.

## 6. Validation protocol (before any real-data result)

1. **GARCH recovery:**
   - Simulate paths with $(\omega,\alpha,\beta)=(10^{-6},0.08,0.90)$, Gaussian and $t_6$ innovations, at $T\in\{2{,}500,10{,}000,40{,}000\}$, 200 replications each.
   - Check: the RMSE of $(\hat\alpha,\hat\beta)$ falls roughly like $T^{-1/2}$ (log-log slope ≈ −0.5 ± 0.15).
   - Check: 95% sandwich-SE coverage is within MC error at the largest $T$.
2. **Aggregation:** the closed-form monthly forecast (D-G3) equals a Monte-Carlo average of simulated cumulative variance.
3. **Ledoit–Wolf:**
   - (a) It matches an independent reimplementation of the LW 2004 formula on fixed data.
   - (b) In simulation with known $\Sigma$ and $p/n\in\{0.2,0.8\}$, its Frobenius loss is below the sample covariance's.
   - (c) $\hat\delta\to0$ as $n\to\infty$ with fixed $p$.
4. **HAR:** recovers coefficients on data simulated from a HAR process.
5. **Backtests:**
   - Kupiec and Christoffersen sizes are about the nominal level in simulation with correct VaR (documenting the small-sample size at $p=1\%$).
   - Power against volatility clustering is shown.
6. **QLIKE:** the minimizer of expected QLIKE given $RV$ is the conditional variance (a numerical check). Units: variance in decimal² per month.

## 7. Decisions requested

1. **Currency of risk inputs:** **A** (USD, registered 60 months; Proposition 1 plus the 2004–2023 USD-vs-EUR check), proposed, or **B** (EUR daily from 1999, a deviation).
2. **GARCH:** rolling 10-year daily window, annual refit, Gaussian QMLE primary and Student-$t$ robustness, EWMA fallback.
3. **VaR target:** the market portfolio (primary). Backtests of the policies' own portfolios belong to Phase 6.
4. **Dependency:** declare **`scipy`** directly in `pyproject.toml`, for the GARCH optimizer and $\chi^2$/$t$ quantiles. It is already installed as a LightGBM dependency, so no new download is needed.

**Study more deeply** 📚:
- Francq & Zakoïan, *GARCH Models* (ch. 7, QMLE asymptotics)
- Ledoit & Wolf (2004, *JMVA*)
- Patton (2011) on robust loss functions
- Christoffersen (1998)
