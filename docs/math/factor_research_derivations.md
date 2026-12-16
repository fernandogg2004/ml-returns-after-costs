# Phase 2: Derivations (phase protocol step 3)

**Status:** approved 2026-11-19 · Companion to `factor_research.md`.
**Notation:** $T$ months, $N_t$ industries; $z_{i,t}\in[-1,1]^K$ rank scores; $\tilde r_{i,t+1}$ the demeaned target; $Z_t$ the $N_t\times(K+1)$ design with an intercept.

---

## D1. Invariances of the rank IC (Lemmas 1–2)

Let $\phi(x)=\mathrm{rank}(x)$, with average ranks for ties. Spearman's $\rho_S(a,b)=\mathrm{corr}(\phi(a),\phi(b))$.

*Lemma 1.* For $c>0$, $\phi(c\,b)=\phi(b)$, because order is preserved. With $\tilde r^{EUR}=g\,\tilde r^{USD}$, where $g=X_{t+1}/X_t>0$, it follows that $\rho_S(z,\tilde r^{EUR})=\rho_S(z,\tilde r^{USD})$. ∎

*Lemma 2.* $\tilde r=r-\bar r\mathbf 1$ is a translation, and translations preserve order, so $\phi(\tilde r)=\phi(r)$. ∎

**Remark.** Both lemmas also hold for a Pearson IC, since Pearson correlation is invariant to positive scaling and to translation. In floating point, Lemma 1 can fail for return differences below about $10^{-16}$ relative, because rounding creates ties (`hypothesis` found such a case in batch d). That is irrelevant at the data's 0.01% resolution.

## D2. Fama–MacBeth: estimand and Proposition 1

**Setup.** If $Z_t$ has full column rank, then $\hat\gamma_t=\arg\min_g\|\tilde r_{t+1}-Z_tg\|^2=(Z_t^\top Z_t)^{-1}Z_t^\top\tilde r_{t+1}$. This is written algebraically here, but computed by QR: $Z_t=Q_tR_t$ and $\hat\gamma_t=R_t^{-1}Q_t^\top\tilde r_{t+1}$, by back-substitution.

**Estimand.** $\gamma:=\mathbb E[\hat\gamma_t]$, the expected monthly cross-sectional slope.
- In general, $\gamma \neq$ the pooled-OLS slope, $\big(\sum_t Z_t^\top Z_t\big)^{-1}\sum_t Z_t^\top \tilde r_{t+1}$, because months are weighted differently.
- With rank scores and $N_t\equiv 49$, $Z_t^\top Z_t$ is nearly constant, so the two nearly coincide (see D3).

**Proposition 1.**
- *Assumptions:*
  - (A1) The sequence $w_t=(\mathrm{vec}\,Z_t,\tilde r_{t+1})$ is strictly stationary and α-mixing with coefficients $\alpha(m)$ of size $-r/(r-2)$ for some $r>2$.
  - (A2) $Z_t$ has full column rank a.s., and $\mathbb E\|\hat\gamma_t\|^{r}<\infty$.
  - (A3) $\Omega=\sum_{h=-\infty}^{\infty}\mathrm{Cov}(\hat\gamma_t,\hat\gamma_{t-h})$ is positive definite.
- *Claims:*
  - (a) $\bar\gamma=\frac1T\sum_t\hat\gamma_t\to\gamma$ a.s.
  - (b) $\sqrt T(\bar\gamma-\gamma)\Rightarrow N(0,\Omega)$.
  - (c) The Newey–West estimator with Bartlett kernel and bandwidth $L_T\to\infty$, $L_T=o(T^{1/2})$, is consistent for $\Omega$, given $\mathbb E\|\hat\gamma_t\|^{4}<\infty$ (Andrews 1991, Thm 1).
- *Proof:*
  - $\hat\gamma_t=h(w_t)$ for a measurable $h$ (on the full-rank event). A measurable function of a single element of an α-mixing sequence is α-mixing with **the same** coefficients, since the σ-fields generated are sub-σ-fields.
  - (a) follows from the ergodic theorem: strictly stationary α-mixing sequences are ergodic.
  - (b) follows from the CLT for α-mixing sequences under (A1)–(A3) (e.g., White 2001, *Asymptotic Theory for Econometricians*, Thm 5.20 [M]).
  - (c) is Andrews (1991). Our $L_T=\lfloor4(T/100)^{2/9}\rfloor=O(T^{2/9})$ satisfies $L_T=o(T^{1/2})$. ∎
- *Notes:*
  - No assumption is made on dependence **across industries within a month**. It enters only through the distribution of $\hat\gamma_t$, which $\Omega$ captures. This is why $T$, not $NT$, is the effective sample size.
  - (A1) is an *assumption* about markets. Structural breaks (e.g., the decline of anomalies after publication) would violate stationarity. This is checked descriptively by splitting $\mathcal O$ into halves (exploratory).
  - **Moments.** $z\in[-1,1]$ is bounded and $N_t\ge 48$, so $\|(Z_t^\top Z_t)^{-1}\|$ is bounded whenever $\kappa(Z_t)$ is bounded. Then $\mathbb E\|\hat\gamma_t\|^4<\infty$ follows from $\mathbb E|\tilde r|^4<\infty$, a *modeling assumption* on monthly returns.

## D3. Counterexample: pooled-OLS standard errors understate uncertainty

Take $N$ industries with a time-invariant characteristic $z_i$, demeaned and scaled so that $\sum_i z_i=0$ and $\frac1N\sum_i z_i^2=1$. Let
$$\tilde r_{i,t+1}=\gamma z_i+u_{i,t+1},\qquad u_{i,t+1}=z_i f_{t+1}+e_{i,t+1},$$
with $f_t\sim(0,\sigma_f^2)$ and $e_{i,t}\sim(0,\sigma_e^2)$ i.i.d. and mutually independent. The common shock $f$ loads on the characteristic itself, e.g., a "value" industry factor.

- **FM:** $\hat\gamma_t=\frac{\sum_i z_i\tilde r_{i,t+1}}{\sum_i z_i^2}=\gamma+f_{t+1}+\frac1N\sum_i z_ie_{i,t+1}$. So $\mathrm{Var}(\bar\gamma)=\frac{1}{T}\big(\sigma_f^2+\sigma_e^2/N\big)$, and the FM time-series variance estimates this correctly.
- **Pooled OLS** gives the same point estimate, since the design is balanced. Its i.i.d. variance formula is $\widehat{\mathrm{Var}}_{iid}=\frac{\sigma_u^2}{\sum_{t,i}z_i^2}=\frac{\sigma_f^2+\sigma_e^2}{NT}$ (using $\frac1N\sum z_i^2=1$ for $\sigma_u^2$ averaged over $i$).
- **Ratio:**
$$\frac{\mathrm{Var}_{true}}{\widehat{\mathrm{Var}}_{iid}}=\frac{N(\sigma_f^2+\sigma_e^2/N)}{\sigma_f^2+\sigma_e^2}=\frac{N\sigma_f^2+\sigma_e^2}{\sigma_f^2+\sigma_e^2}\ \xrightarrow{\ \sigma_e\to0\ }\ N.$$
- **For $N=2$, $z=(-1,1)$:** the ratio is $(2\sigma_f^2+\sigma_e^2)/(\sigma_f^2+\sigma_e^2)\in[1,2]$.
- **With $N=49$:** naive standard errors can be up to $\sqrt{49}=7$ times too small. This is the quantitative content of "N assets do not give N independent observations".
- The Monte Carlo in the spec (§6.3) reproduces this ratio, and a numerical check of the formula is given below.

## D4. Long-run variance of an AR(1) (NW validation target)

For $x_t=\rho x_{t-1}+e_t$ with $|\rho|<1$ and $e_t\sim(0,\sigma^2)$ i.i.d.: $\gamma(h)=\frac{\sigma^2}{1-\rho^2}\rho^{|h|}$. So
$$\omega=\sum_{h=-\infty}^{\infty}\gamma(h)=\frac{\sigma^2}{1-\rho^2}\Big(1+\frac{2\rho}{1-\rho}\Big)=\frac{\sigma^2}{1-\rho^2}\cdot\frac{1+\rho}{1-\rho}=\frac{\sigma^2}{(1-\rho)^2}.$$
**Expected finite-sample bias of Bartlett NW** (useful for the acceptance tolerance). With weights $1-|h|/(L+1)$, $\mathbb E\hat\omega\approx\sum_{|h|\le L}(1-\tfrac{|h|}{L+1})\gamma(h)$. With $L=5$, this is below $\omega$ by **0% ($\rho=0$), 11.0% ($\rho=0.3$) and 29.8% ($\rho=0.6$)**, computed exactly in the check below. That is an **approximation** that ignores the $O(1/T)$ estimation of $\gamma(h)$.
- *Consequence:* if the IC or $\hat\gamma_t$ series are strongly persistent, NW at $L=5$ **understates** uncertainty. The fixed-$b$ critical values (spec §1) partly compensate. The persistence of each series is reported, so this is visible, not hidden.

## D5. Spearman–Pearson translation (economic size)

If, within a month, $(z,r)$ were bivariate normal with Pearson correlation $\rho_P$, then $\rho_S=\frac{6}{\pi}\arcsin(\rho_P/2)$ (Pearson 1907; Kruskal 1958 [M]). So $\rho_P=2\sin(\pi\rho_S/6)\approx\frac{\pi}{3}\rho_S$ for small $\rho_S$, and
$$\mathbb E[r\mid z]-\mathbb E[r]=\rho_P\,\frac{\sigma_r}{\sigma_z}(z-\mathbb E z).$$
A one-standard-deviation move in the signal is therefore worth about $\rho_P\sigma_{xs}$ of return, where $\sigma_{xs}$ is the cross-sectional dispersion. *Approximation*: rank scores are uniform, not normal, and returns are fat-tailed. It is used for economic interpretation only, never for inference.

## D6. Monotonicity (Patton–Timmermann 2010), in brief

With quintile means $\mu_1,\dots,\mu_5$ and differences $\Delta_j=\mu_{j+1}-\mu_j$:
- $H_0:\ \min_j\Delta_j\le 0$
- $H_1:\ \min_j\Delta_j>0$ (strictly increasing; for a negative IC sign, apply it to $-\Delta$)

The statistic is $\hat J=\min_j\hat\Delta_j$, with a stationary-bootstrap $p$-value from the recentred $\hat J^*$. Validity rests on the bootstrap's conditions (stationarity and mixing, as in D2). Size and power are checked in simulation (spec §6.5).

---

### Numerical check of D3 and D4 (2026-11-19)

| Check | Result |
|---|---|
| D3 formula, $N=49$ | SE ratio (true/naive) = 5.00 ($\sigma_f=\sigma_e$), 6.97 ($\sigma_e=0.1\sigma_f$), 2.41 ($\sigma_e=3\sigma_f$) |
| D3 Monte Carlo, $N=49$, $T=284$, 2,000 reps, $\sigma_f=1\%$, $\sigma_e=3\%$ | sd($\bar\gamma$) 0.000645 vs. theory 0.000646. Naive pooled SE 0.000268. **Ratio 2.41 = theory 2.41.** |
| D4, $L=5$ | relative bias of $\mathbb E\hat\omega$: 0.0% / −11.0% / −29.8% for ρ = 0 / 0.3 / 0.6 |

These become unit tests in the implementation batches. The Monte Carlo is reproduced as a simulation-recovery test with a fixed seed.
