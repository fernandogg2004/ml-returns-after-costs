# Phase 2: Factor research, specification

**Status:** approved on 2026-11-19: Option A (two-sided Holm) and quintiles, logged as D-004. Derivations in `factor_research_derivations.md`.
**Implements:** `RESEARCH_PLAN.md` §4 under R3, and the confirmatory **H1** test of `docs/preregistration.md` §6.
**Data:** `load_panel()` only (holdout-guarded). Characteristics $k\in\{$mom, rev, vol1, vol12, beta, bm, size, nfirms$\}$ (8), with rank scores $z_{k,i,t}\in[-1,1]$ and the demeaned target $\tilde r_{i,t+1}$.

**Samples.**
- **Confirmatory:** $\mathcal O$ = feature months 2000-01 → 2023-08, so $T=284$.
- **Descriptive (in-sample history):** 1970-01 → 1999-12, $T=360$. Reported separately and never pooled with $\mathcal O$.

**Firewall.** Phase 2 results **do not change** the pre-registered feature set, models or policies (pre-registration §3–4). This rules out selecting features on $\mathcal O$ and then "testing" them on $\mathcal O$.

---

## 1. Information coefficient (IC)

**Definition.** $IC_{k,t} = \mathrm{corr}_S(z_{k,\cdot,t},\ \tilde r_{\cdot,t+1})$ over $i\in\mathcal U_t$ with a non-missing label, where $\mathrm{corr}_S$ is Spearman (Pearson on ranks, average ranks for ties).

**Lemma 1 (currency invariance).** $IC_{k,t}$ is identical whether $\tilde r$ is in USD or EUR.
*Proof:* $\tilde r^{EUR}_{\cdot,t+1}=(X_{t+1}/X_t)\,\tilde r^{USD}_{\cdot,t+1}$ (pre-registration §1.2), and Spearman correlation is invariant to multiplication by a positive constant. ∎

**Lemma 2 (demeaning is irrelevant for IC).** $\mathrm{corr}_S(z,\tilde r)=\mathrm{corr}_S(z,r)$, because subtracting the cross-sectional mean preserves ranks. ∎
So the IC measures purely cross-sectional (relative) predictability, matching the fully-invested policies.

**Estimand.** $\mu_k = \mathbb E[IC_{k,t}]$. **Estimator.** $\hat\mu_k=\frac1T\sum_t IC_{k,t}$.

**Inference.**
- $t_k = \hat\mu_k/\sqrt{\hat\Omega_k/T}$, where $\hat\Omega_k$ is the Newey–West long-run variance with Bartlett kernel and lag $L=\lfloor 4(T/100)^{2/9}\rfloor$. That gives $L=5$ for $T=284$.
- *Assumptions* (Proposition 1, §3): $\{IC_{k,t}\}$ is strictly stationary and α-mixing, with mixing coefficients summable to a suitable power and $\mathbb E|IC|^{2+\delta}<\infty$. The latter holds trivially, since $|IC|\le1$.
- **Robustness:** fixed-$b$ critical values (Kiefer & Vogelsang 2005), with $b=(L+1)/T$ for our weights $1-h/(L+1)$.
  - *Amended at implementation (2026-11-19).* The polynomial approximation recalled from memory could not be verified from a primary source. Because the fixed-$b$ limit is **pivotal**, its critical values are instead **computed by simulation** (`fixed_b_critical_value`, iid $N(0,1)$ data, $T_{sim}=1000$, 20,000 draws).
  - The simulated values lie 0.01–0.04 below the recalled polynomial for $b\in[0.001,0.5]$. That is close, but the gap is consistently one-sided, which suggests a small systematic difference such as the finite $T_{sim}$, so the polynomial serves only as a sanity anchor in the tests.
  - For $b=6/284$, $c\approx 2.006$, vs. 1.96 under the normal limit.

**Effect sizes reported:**
- $\hat\mu_k$ with a 95% CI
- the IC information ratio $\hat\mu_k/\hat\sigma(IC_k)$
- the share of months with $IC>0$
- **Economic translation:** under joint normality, a rank IC of $\rho$ roughly corresponds to a cross-sectional return spread of about $\rho\,\sigma_{xs}$ per standard deviation of signal, where $\sigma_{xs}$ is the cross-sectional return dispersion. This is reported as an *approximation*.

**IC decay** (exploratory): $IC^{(h)}_{k,t}=\mathrm{corr}_S(z_{k,t},\tilde r_{t+h})$ for $h=1,\dots,12$.
- Overlap: the series for different $h$ use different targets, and each $h$ has its own HAC standard error.
- Labels at $t+h$ must lie before the holdout, so the sample shrinks with $h$.

## 2. H1 test, and a gap in the pre-registration ⚠️

The pre-registration states "one-sided t on IC mean, Holm across 8", **but registers no expected sign per characteristic.** A one-sided test whose direction is chosen after seeing the data would be invalid. Signs are genuinely ambiguous at the industry level:
- **1-month return:** single stocks *reverse* (Jegadeesh 1990), while **industries continue** (Moskowitz & Grinblatt 1999).
- **Low volatility and beta:** usually negative premia.
- **Size and number of firms:** weak at the industry level.

| Option | H1 test | Pros / cons |
|---|---|---|
| **A (proposed)** | **Two-sided** $H_0:\mu_k=0$ for each $k$, Holm at family-wise α = 0.05 | No sign to guess; slightly less power. A conservative and honest correction of the gap. |
| B | One-sided, with literature signs registered now (before any $\mathcal O$ IC is computed): mom +, rev + (industry), vol1 −, vol12 −, beta −, bm +, size −, nfirms 0 → two-sided | More power, but "rev +" and the industry signs are contestable, and a wrong sign costs all power |

Either option becomes **deviation D-004**, logged before any computation on $\mathcal O$.

**H1-model** (ridge and LightGBM forecast ICs) is computed in Phase 3. The same sign issue does not arise there: a forecast is predictive only if its IC is greater than 0, so one-sided is natural.

## 3. Fama–MacBeth

**Model.** Each month, $\tilde r_{i,t+1} = \gamma_{0,t}+\sum_k \gamma_{k,t} z_{k,i,t}+u_{i,t+1}$, for $i\in\mathcal U_t$. Run univariately (one $k$) and multivariately (all 8 plus the missing indicators).
- $\hat\gamma_t$ is computed by least squares with **QR (`numpy.linalg.lstsq`)**, never $(Z^\top Z)^{-1}$. The condition number $\kappa(Z_t)$ is recorded each month.
- Months with $\kappa>10^6$ are flagged: size and nfirms are expected to be collinear.
- **Interpretation:** $z$ ranges over $[-1,1]$, so $2\gamma_k$ is the return spread between the top- and bottom-ranked industry in $k$, holding the other characteristics fixed.

**Estimator.** $\bar\gamma=\frac1T\sum_t\hat\gamma_t$, with NW standard errors as in §1.

**Proposition 1 (validity of FM inference). To be proved in the derivations note.**
- *Assumptions:*
  - (i) $\{\hat\gamma_t\}$ is a strictly stationary, α-mixing sequence with $\mathbb E\|\hat\gamma_t\|^{2+\delta}<\infty$ and mixing coefficients of size $-(2+\delta)/\delta$ (Andrews 1991). This requires $Z_t$ to have full column rank in every month, which is checked via $\kappa(Z_t)$.
  - (ii) the target estimand is $\gamma=\mathbb E[\hat\gamma_t]$, the average conditional cross-sectional slope. This is not a structural risk premium.
- *Claim:* then $\sqrt T(\bar\gamma-\gamma)\Rightarrow N(0,\Omega)$, with $\Omega$ the long-run variance of $\hat\gamma_t$, and NW with $L\to\infty$, $L/T\to0$ is consistent for $\Omega$.
- *Why this handles cross-sectional dependence:* $\hat\gamma_t$ already aggregates the month-$t$ cross-section. Any correlation of $u_{i,t+1}$ across $i$ only affects $\mathrm{Var}(\hat\gamma_t)$, which the time-series variance estimates directly. So **N industries do not give N independent observations; T is the sample size**.
- *What it does **not** handle:* errors-in-variables. That issue doesn't arise here, because $z$ are observed characteristics, not estimated betas. Beta *as a characteristic* is an estimated quantity, but it is used as a regressor value, not as a sampling-error-corrected structural loading, and this is stated as a limitation.
- *Counterexample to naive SEs:* if $u_{i,t+1}=f_{t+1}+e_{i,t+1}$ with a common shock $f$ correlated with $z$, pooled-OLS SEs computed as if $NT$ observations were independent are too small by a factor of order $\sqrt N$. FM avoids this. The derivations note will show it with a 2-industry example.

## 4. Portfolio sorts (Layer-B descriptive)

- **Quintiles, not deciles (proposed):** with $N=49$, deciles would hold about 5 industries each, which is too noisy. Quintiles hold about 10. This is a small deviation from plan §4's wording and is part of D-004.
- **Construction:** each month, sort on $z_{k,t}$ into quintiles (ties broken by industry code, a deterministic rule) and form equal-weighted quintile returns over $t+1$ in USD. The **long–short** is Q5 − Q1.
- **Monotonicity:** the Patton & Timmermann (2010) MR test, using a stationary-bootstrap $p$-value. It tests $H_0$: weakly non-increasing pattern, against strictly increasing (for the sign of the IC).
- **Alpha:** time-series regression of Q5 − Q1 (USD) on FF3 factors (snapshot S3), with NW standard errors.
  - Carhart/FF5 factors are not in the snapshot. Adding them needs a download (to be asked when implementing).
  - L/S returns are USD, because the factors are USD. The EUR version differs by the factor $X_{t+1}/X_t$ (Lemma 1 logic), and is reported for completeness.

## 5. Multiple testing

- **Confirmatory:** H1 only, family = 8 characteristics, with Holm at FWER 0.05 (pre-registration).
- **Everything else in Phase 2 is exploratory:** IC decay, FM, sorts, alphas and the pre-sample results. These are reported with unadjusted p-values, labelled exploratory, plus a Benjamini–Yekutieli q-value across all Phase 2 exploratory tests.
- $|t|>3$ (Harvey–Liu–Zhu) is shown only as a heuristic column.
- Every run is appended to `experiments/log.csv` (`phase=2`).

## 6. Validation protocol (simulation recovery and acceptance tests)

1. **Hand cases:**
   - Spearman IC with ties vs. a hand computation
   - NW variance of a short series vs. a hand calculation
   - quintile assignment with $N=49$ and ties
2. **NW on a known process:**
   - For AR(1), $x_t=\rho x_{t-1}+e_t$, the long-run variance is $\sigma^2/(1-\rho)^2$.
   - Check the NW estimate converges as $T$ grows (T = 250, 1000, 4000) for $\rho\in\{0,0.3,0.6\}$.
   - Report the bias at $T=284$.
3. **FM recovery and size:**
   - Simulate $N=49$, $T=284$ panels: $\tilde r_{i,t+1}=\gamma_t^\top z_{i,t}+u_{i,t+1}$, with $\gamma_t=\gamma+\eta_t$, $\eta_t$ AR(1) with ρ = 0.3, and cross-sectionally correlated $u$ (one common factor).
   - Check: (a) $\bar\gamma\to\gamma$; (b) 95% NW CI coverage within Monte Carlo error of 95% over 2,000 replications; (c) under $\gamma=0$, rejection rate of 5% ± MC error, with pooled-OLS SEs shown to over-reject (the counterexample, quantified).
4. **IC test size:** under no predictability (z independent of $\tilde r$), the rejection rate of the IC $t$-test at $T=284$ is 5% ± MC error, with NW and with fixed-$b$.
5. **MR test:** size under a flat pattern, and power under a monotone pattern, in simulation.
6. **Dimensional check:**
   - IC is dimensionless.
   - $\gamma$ is in return per unit $z$ (decimal per month).
   - Alpha is in decimal per month.
   - All results are reported in % per month and annualized with the stated convention: ×12 for means and ×√12 for volatilities, labelled as *approximations*.

## 7. Decisions requested

1. **H1 sign gap:** Option **A** (two-sided, Holm), proposed, or Option B (one-sided with registered literature signs). This is logged as D-004 before any $\mathcal O$ computation.
2. **Quintiles instead of deciles** for $N=49$ (also D-004).
3. Permission, at implementation time, to download Carhart and FF5 factors (French library, public). Otherwise alphas are FF3-only.
4. Approve the simulation-validation protocol in §6 as the acceptance criteria.

**Study more deeply** 📚:
- Moskowitz & Grinblatt (1999, *JF*) on industry momentum
- Patton & Timmermann (2010, *JFE*) on monotonicity tests
- Kiefer & Vogelsang (2005, *Econometric Theory*) on fixed-$b$ asymptotics
