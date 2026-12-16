# Phase 4: Derivations (phase protocol step 3)

**Status:** approved 2026-11-20 · Companion to `risk_models.md`. The numerical checks are at the end.

---

## D-G1. GARCH log-likelihoods

Let $\varepsilon_d=\sigma_d z_d$, with $z_d$ i.i.d., $\mathbb E z=0$, $\mathbb E z^2=1$, and $\sigma_d$ $\mathcal F_{d-1}$-measurable. By the change of variables $\varepsilon=\sigma z$, the conditional density is $f_\varepsilon(\varepsilon\mid\mathcal F_{d-1})=\sigma_d^{-1}f_z(\varepsilon/\sigma_d)$, so $\ell=\sum_d[\ln f_z(\varepsilon_d/\sigma_d)-\ln\sigma_d]$.

- **Gaussian:** $f_z=\phi$ gives $\ell_d=-\tfrac12[\ln2\pi+\ln\sigma_d^2+\varepsilon_d^2/\sigma_d^2]$. Maximizing this when $z$ is not Gaussian is **QMLE**. It is consistent for $(\omega,\alpha,\beta)$ under $\mathbb E z^4<\infty$ and strict stationarity (Francq & Zakoïan, Thm 7.1–7.2), with sandwich standard errors $J^{-1}IJ^{-1}$.
- **Standardized Student-$t$** ($\nu>2$): if $T\sim t_\nu$ then $\mathrm{Var}\,T=\nu/(\nu-2)$, so $z=T\sqrt{(\nu-2)/\nu}$ has unit variance, with density
$$f_z(z)=\frac{\Gamma(\frac{\nu+1}2)}{\Gamma(\frac\nu2)\sqrt{\pi(\nu-2)}}\Big(1+\frac{z^2}{\nu-2}\Big)^{-\frac{\nu+1}2}.$$
  Hence the spec's $\ell_d$. *Check:* $\int f_z=1$ and $\int z^2f_z=1$ (numerical, below).

## D-G2. Stationarity: two different conditions

Take expectations of $\sigma_d^2=\omega+\alpha\varepsilon_{d-1}^2+\beta\sigma_{d-1}^2$, using $\mathbb E[\varepsilon^2_{d-1}]=\mathbb E[\sigma^2_{d-1}]$. Then $m_d=\omega+(\alpha+\beta)m_{d-1}$ for $m_d=\mathbb E\sigma_d^2$.
- **Proposition (covariance stationarity).** A finite constant solution $m=\omega/(1-\alpha-\beta)>0$ exists **iff** $\alpha+\beta<1$. If $\alpha+\beta\ge1$ and $\omega>0$, $m_d$ diverges. ∎
- **Strict stationarity** (Nelson 1990) holds iff $\gamma:=\mathbb E\ln(\alpha z^2+\beta)<0$, which is weaker.
- **Counterexample:** IGARCH with $\alpha=0.1$, $\beta=0.9$ has $\alpha+\beta=1$, so it is **not** covariance stationary. Yet $\gamma<0$ for Gaussian $z$ by Jensen, since $\mathbb E\ln(\cdot)<\ln\mathbb E(\cdot)=\ln 1=0$. So it **is** strictly stationary.
- **Consequence for us:** the spec enforces $\alpha+\beta<1$, which is needed for $\bar\sigma^2$ and for D-G3, not merely for estimation.

## D-G3. Monthly variance forecast

For $h\ge2$: $\mathbb E_t\sigma^2_{d+h}=\omega+(\alpha+\beta)\mathbb E_t\sigma^2_{d+h-1}$, because $\mathbb E_t\varepsilon^2_{d+h-1}=\mathbb E_t\sigma^2_{d+h-1}$. With $\phi=\alpha+\beta$ and $\bar\sigma^2=\omega/(1-\phi)$:
$$\mathbb E_t\sigma^2_{d+h}-\bar\sigma^2=\phi^{h-1}(\sigma^2_{d+1}-\bar\sigma^2)\ \Rightarrow\ h_{t+1\mid t}=\sum_{h=1}^{n}\mathbb E_t\sigma^2_{d+h}=n\bar\sigma^2+(\sigma^2_{d+1}-\bar\sigma^2)\frac{1-\phi^n}{1-\phi}.$$
**Approximation in use:** $\mathbb E_t RV_{t+1}=h_{t+1\mid t}$ requires the daily mean to be zero and daily returns to be uncorrelated within the month. Neither holds exactly. The error is checked empirically by the QLIKE evaluation, not assumed away.

## D-LW. Ledoit–Wolf shrinkage to the scaled identity

LW 2004 use the normalized Frobenius inner product $\langle A,B\rangle=\mathrm{tr}(AB^\top)/p$. Let $\mu=\langle\Sigma,I\rangle$.

- **Theorem (LW 2004, Thm 2.1, oracle).** Among $\rho_1I+\rho_2S$, the minimizer of $\mathbb E\|\Sigma^*-\Sigma\|^2$ is
$$\Sigma^*=\frac{\beta^2}{\delta^2}\mu I+\frac{\alpha^2}{\delta^2}S,\quad \alpha^2=\|\Sigma-\mu I\|^2,\ \beta^2=\mathbb E\|S-\Sigma\|^2,\ \delta^2=\mathbb E\|S-\mu I\|^2.$$
  *Key step:* $\mathbb E S=\Sigma$ makes the cross term vanish, so $\delta^2=\alpha^2+\beta^2$ (Pythagoras). The problem is then a 1-D projection.
- **Estimators (LW Lemmas 3.2–3.3, consistent as $n\to\infty$ with $p/n$ bounded and finite 4th moments):**
  - $m=\langle S,I\rangle$, $d^2=\|S-mI\|^2$
  - $\bar b^2=\frac{1}{n^2}\sum_k\|x_kx_k^\top-S\|^2$, $b^2=\min(\bar b^2,d^2)$, $a^2=d^2-b^2$
  - $\hat\Sigma=\frac{b^2}{d^2}mI+\frac{a^2}{d^2}S$. The shrinkage intensity is $\hat\delta=b^2/d^2\in[0,1]$.
- **Properties:** $\hat\Sigma$ is positive definite whenever $\hat\delta>0$, since $\lambda_{\min}\ge\hat\delta m>0$. So it is invertible even when $p>n$. Here $p=49$, $n=60$, and $p/n=0.82$, a regime where $S$ is badly conditioned.
- *Demeaning* with 60 observations uses one degree of freedom. LW's derivation assumes known zero means. Using the sample mean is a standard *approximation*, stated here.

## D-V. VaR backtests

Hits $I_t=\mathbb 1\{r_t<-\mathrm{VaR}_t\}$, with nominal rate $p$.
- **Kupiec:** $L(\pi)=(1-\pi)^{T-x}\pi^x$ with MLE $\hat\pi=x/T$. $LR_{uc}=-2[\ln L(p)-\ln L(\hat\pi)]\to\chi^2_1$ under $H_0:\pi=p$ (Wilks; interior parameter).
- **Christoffersen:**
  - Transition counts $n_{ij}$ (from state $i$ to $j$), with MLEs $\hat\pi_{01}=\frac{n_{01}}{n_{00}+n_{01}}$ and $\hat\pi_{11}=\frac{n_{11}}{n_{10}+n_{11}}$.
  - $LR_{ind}=-2[\ln L(\hat\pi)-\ln L(\hat\pi_{01},\hat\pi_{11})]\to\chi^2_1$ under independence.
  - $LR_{cc}=LR_{uc}+LR_{ind}\to\chi^2_2$ (asymptotically).
  - *Edge cases:* $0\ln0:=0$. If $n_{10}+n_{11}=0$ (no hit followed by an observation), $\hat\pi_{11}$ is undefined and $LR_{ind}$ is reported as NaN, never silently set to 0.
- **Small-sample caveat:** with $T=284$ and $p=0.01$, $\mathbb E x\approx2.8$. The $\chi^2$ calibration is poor, so the actual size is reported from simulation.

## D-Q. QLIKE is minimized by the conditional variance

For $h>0$, $\mathbb E[L\mid\mathcal F]=\mathbb E[RV\mid\mathcal F]/h+\ln h-\mathbb E[\ln RV\mid\mathcal F]-1$.
- First-order condition: $-\mathbb E[RV\mid\mathcal F]/h^2+1/h=0$, so $h^*=\mathbb E[RV\mid\mathcal F]$.
- The second derivative at $h^*$ is $1/h^{*2}>0$.
- Since $\mathbb E[RV\mid\mathcal F]$ is the conditional variance under D-G3's assumptions, QLIKE ranks forecasts consistently despite the noisy proxy (Patton 2011). ∎

---

### Numerical checks (2026-11-20)

| Check | Result |
|---|---|
| D-G1: standardized $t$ density, ν ∈ {4.5, 6, 30} | $\int f_z=1.00000000$ and $\int z^2f_z=1.00000000$ (quadrature) |
| D-G2: IGARCH(0.1, 0.9), Gaussian $z$ | $\gamma=\mathbb E\ln(\alpha z^2+\beta)=-0.00824<0$. **Strictly but not covariance stationary**, confirming the counterexample. |
| D-G3: monthly forecast, $(\omega,\alpha,\beta)=(10^{-6},0.08,0.90)$, $n=21$, $\sigma^2_{d+1}=3\bar\sigma^2$ | closed form $2.77872\times10^{-3}$ vs. MC (200k paths) $2.77890\times10^{-3}$: difference +0.006%, MC s.e. 0.062% |
| D-LW: $p=49$, $n=60$, known Σ, 400 draws | oracle intensity 0.613 vs. mean estimate 0.606. Frobenius loss: $S$ 1.09e-5, LW **4.25e-6** (−61%) |
| D-V: Kupiec, $T=284$, $p=1\%$ | **actual size 8.4% at nominal 5%** (exact binomial distribution of hits) |
| D-Q: QLIKE minimizer, Gamma-distributed RV | $\arg\min_h=1.000=\mathbb E[RV]$ |

**Consequence of the Kupiec check:** at our sample size the χ² approximation over-rejects by about 70% (8.4% vs. 5%). The implementation therefore reports an **exact p-value** from the Binomial($T,p$) distribution of the hit count, alongside the asymptotic one, and decisions use the exact p-value. Christoffersen's tests get their size by simulation (spec §6.5).
