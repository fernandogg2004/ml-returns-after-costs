# Tail risk: expected-shortfall backtests and a CVaR target

> Status: **approved 2026-12-15** (decisions 1–5 as in §5, first option each). RESEARCH_PLAN.md §1.5 and §6 ("Advanced: Acerbi–Székely ES backtest; CVaR as an alternative risk measure"). **Completed 2026-12-15**; results in `docs/results/tail_risk.md`.
>
> **Evidence status.** Nothing here is pre-registered, and no new hypothesis is added to the pre-registration. Part A is a **diagnostic** of the Phase 4 risk models with a decision rule fixed in advance. Part B is **exploratory**: 𝓔 (2012-01 … 2023-09) has been used for H4/H5 and its results are known, and 𝓗 is spent. Any confirmatory claim about a CVaR policy would need new data (the live record), which this spec does not propose.

## 0. Questions

- **Q-A (backtest).** Do the Phase 4 market risk forecasts (GARCH-N and GARCH-t, zero mean) give correct one-month **expected shortfall** at 97.5% over 𝒪 (2000-01 … 2023-08, $T=284$)? Which of the two forecasts the (VaR, ES) pair better?
- **Q-B (policy).** If the common target $w^*_t$ is built from **CVaR** instead of variance, how do P2 and P3 change on 𝓔: holdings, turnover, realized tail losses and certainty equivalent?

## 1. Notation, units and timing

- $X_{t+1}$: simple monthly return of the USD market (Phase 4 series) for month $t+1$, in decimal units (0.01 = 1%). Losses are negative returns.
- $h_t$: monthly variance forecast made at the close of month $t$ (Phase 4 GARCH-N or GARCH-t, aggregated from daily fits), units return². Information set $\mathcal F_t$: data up to the close of month $t$.
- Tail level $\alpha\in(0,1)$, the probability in the left tail (primary $\alpha=0.025$, i.e. 97.5%).
- Sign convention: $\mathrm{VaR}_t$ and $\mathrm{ES}_t$ are **positive loss amounts** (as in `risk/backtest.py`), $\mathrm{VaR}_t=-q_\alpha(X_{t+1}\mid\mathcal F_t)$ and $\mathrm{ES}_t=-\mathbb E[X_{t+1}\mid X_{t+1}\le -\mathrm{VaR}_t,\mathcal F_t]$.
- **Modeling assumption (inherited from Phase 4):** conditional mean zero. Phase 4 found this makes VaR conservative (2.8% hits at 5%). The same bias is expected for ES and is reported, not corrected, so that the diagnostic tests the models actually used.

## Part A. Expected-shortfall backtests (Q-A)

### A1. ES of the two forecast distributions

With $Z$ the standardized innovation and $X_{t+1}=\sqrt{h_t}\,Z$:

- **Normal:** $\mathrm{VaR}_t=z_{1-\alpha}\sqrt{h_t}$, $\mathrm{ES}_t=\sqrt{h_t}\,\varphi(z_{1-\alpha})/\alpha$.
- **Unit-variance Student-$t_\nu$** ($\nu>2$; $q=t_\nu^{-1}(1-\alpha)>0$, $g_\nu$ the $t_\nu$ density):
  $\mathrm{VaR}_t=\sqrt{\tfrac{\nu-2}{\nu}}\,q\sqrt{h_t}$, $\mathrm{ES}_t=\sqrt{\tfrac{\nu-2}{\nu}}\;\frac{g_\nu(q)}{\alpha}\,\frac{\nu+q^2}{\nu-1}\,\sqrt{h_t}$.

**Lemma A1.** For a continuous distribution, $\mathrm{ES}=\frac1\alpha\int_0^\alpha \mathrm{VaR}_u\,du$, and the two formulas above follow by integrating the normal and $t_\nu$ tails (derivation in `tail_risk_derivations.md`; checked numerically in V1).

$\nu$ for the monthly t forecast: the per-origin daily ν from the Phase 4 GARCH-t fit, exactly as Phase 4's VaR used it. **Approximation:** a sum of ~21 daily t-innovations is closer to normal than $t_\nu$; Phase 4 made the same choice and it is kept for comparability.

### A2. Acerbi–Székely statistics (Acerbi & Székely, 2014, *Risk*)

Hit $I_t=\mathbf 1\{X_{t+1}<-\mathrm{VaR}_t\}$, $N=\sum_t I_t$.

- $Z_2=\sum_{t}\frac{X_{t+1}I_t}{T\alpha\,\mathrm{ES}_t}+1$ (unconditional).
- $Z_1=\frac1N\sum_t\frac{X_{t+1}I_t}{\mathrm{ES}_t}+1$ if $N>0$ (conditional on exceedances; undefined when $N=0$, reported as n/a, as for Christoffersen in Phase 4).

**Proposition A2.** If $X_{t+1}\mid\mathcal F_t$ has the forecast distribution $P_t$, which is continuous, then $\mathbb E[Z_2]=0$.
*Proof.* $\mathbb E[X_{t+1}I_t\mid\mathcal F_t]=\int_{-\infty}^{-\mathrm{VaR}_t}x\,dP_t=-\alpha\,\mathrm{ES}_t$ by the definition of ES with $P_t(X\le-\mathrm{VaR}_t)=\alpha$. Dividing by $T\alpha\mathrm{ES}_t$ and summing $T$ terms gives $\mathbb E[Z_2]=-1+1=0$ by iterated expectations. ∎
$Z_2<0$ means realized tail losses are larger than forecast (risk **under**-estimated). The test is one-sided: reject when $Z_2$ is too negative.

**p-values (as in Acerbi–Székely).** Simulate $M=100{,}000$ independent samples $X^{(m)}_{t+1}\sim P_t$, $t=1..T$, compute $Z_2^{(m)}$, and set $p=\#\{Z_2^{(m)}\le Z_2^{obs}\}/M$ (same for $Z_1$). **Approximation:** this conditions on the estimated $P_t$ and ignores parameter-estimation error; V6 measures what that does to the size.

**Decision rule (fixed now).** At 5%, "ES forecast rejected" if $p(Z_2)<0.05$. Two models are backtested, so the two p-values are Holm-adjusted. $Z_1$ and the per-industry results are descriptive.

### A3. Comparative backtest with a joint scoring function

ES alone is not elicitable, but (VaR, ES) jointly is (Fissler & Ziegel, 2016, *Ann. Statist.*). Use the FZ0 loss of Patton, Ziegel & Chen (2019, *J. Econometrics*), written for the return quantile $v=-\mathrm{VaR}<0$ and $e=-\mathrm{ES}<v$:

$$L_{FZ0}(v,e;x)=-\frac{1}{\alpha e}\mathbf 1\{x\le v\}(v-x)+\frac ve+\ln(-e)-1 .$$

**Proposition A3 (cited, Patton, Ziegel & Chen 2019, §2; a member of the class characterized by Fissler & Ziegel 2016).** $L_{FZ0}$ is strictly consistent for (VaR, ES) when $e<0$: the expected loss is minimized at the true pair. Unitless in the sense that rescaling $x,v,e$ by $c>0$ adds $\ln c$ to every model's loss, so loss **differences** are scale-free. (Dimensional check.)

Compare GARCH-N and GARCH-t with a Diebold–Mariano test on $d_t=L^N_t-L^t_t$, Newey–West HAC with the same lag rule as H3 ($\lfloor4(T/100)^{2/9}\rfloor=5$). Descriptive: one comparison, no registered hypothesis.

### A4. Industries (descriptive)

The same ES forecasts for each of the 49 industries (Phase 4 per-industry GARCH-N/t variance forecasts), $Z_2$ p-values and FZ0 differences per industry. Reported as a distribution (how many reject at 5%, median p). Industries are strongly dependent, so 49 p-values are **not** 49 independent tests and no pooled test is formed.

### A5. Power (stated in advance)

At $\alpha=2.5\%$ and $T=284$ the expected number of exceedances is 7.1. Acerbi–Székely report useful power for $Z_2$ at $T=250$ only against substantial misspecification (e.g. normal forecasts of $t_3$ data). A non-rejection here is therefore weak evidence of correct ES; it is **not** a claim of correctness.

## Part B. A CVaR target (Q-B, exploratory)

### B1. Problem

At each origin $t$, with the same forecast $\mu_t$ and the same 60-month return window used for $\Sigma_t$ (EUR from 2003-12, USD before; D-007), scenarios $r_{t,s}\in\mathbb R^{49}$, $s=1..S$ ($S=60$, equally weighted, historical simulation):

$$\mathrm{CVaR}_\beta(w)=\min_\zeta\ \zeta+\frac{1}{(1-\beta)S}\sum_s(-r_{t,s}^\top w-\zeta)^+ ,$$
$$w^{C}_t(\lambda)=\arg\max_{w\in\Delta}\ \mu_t^\top w-\lambda\,\mathrm{CVaR}_\beta(w),\qquad \Delta=\{w\ge0,\ \mathbf 1^\top w=1\}.$$

Units: $\mu_t^\top w$ and CVaR are monthly returns; $\lambda$ is dimensionless.

**Proposition B1 (Rockafellar & Uryasev, 2000, *J. Risk*, Thm 2).** Minimizing $F_\beta(w,\zeta)$ jointly over $(w,\zeta)$ is equivalent to minimizing $\mathrm{CVaR}_\beta(w)$ over $w$, and $F_\beta$ is convex. Hence $w^C_t$ solves the **linear program**
$\max\ \mu^\top w-\lambda\zeta-\frac{\lambda}{(1-\beta)S}\sum_s u_s$ s.t. $u_s\ge -r_s^\top w-\zeta$, $u_s\ge0$, $w\in\Delta$.

**Existence:** the feasible set is nonempty and the objective is bounded above on it ($w$ in a compact simplex; for fixed $w$ the optimal $\zeta$ is finite), so an optimum exists. **Uniqueness fails in general.** *Counterexample:* two industries with identical scenario returns and identical $\mu$; every split between them is optimal. (The MV target does not have this problem when $\Sigma_t\succ0$: Lemma 1 of `policies.md`.)

**Tie-break (routine, documented):** a second-stage LP, among the optimal set (objective within $10^{-9}$ of the optimum), minimizes $\lVert w-w^*_t(\gamma)\rVert_1$, the distance to the mean–variance target. This makes $w^C_t$ deterministic and changes the MV target only where the CVaR problem is indifferent.

**Solver:** `scipy.optimize.linprog` with HiGHS (already a dependency; no download). 49 + 1 + 60 variables, 60 constraints: trivially small.

### B2. The tail-risk scale

**Choice of $\beta$ (decision 3).** With $S=60$, $\beta=0.90$ puts 6 scenarios in the tail and $\beta=0.95$ only 3. Recommended: $\beta=0.90$; 3 monthly observations are too few to estimate a tail mean.

**Choice of $\lambda$ (decision 4).** $\lambda$ and the variance aversion $\gamma$ are not comparable directly. *Approximation:* for normal returns $\mathrm{CVaR}_\beta(w)=-\mu^\top w+k_\beta\sigma(w)$ with $k_\beta=\varphi(z_\beta)/(1-\beta)$, so CVaR penalizes **volatility** and MV penalizes **variance**: no single $\lambda$ reproduces the MV target at every risk level. Recommended rule, fixed before any evaluation and using **ex-ante quantities only**: on 𝒦 origins (2000-01 … 2011-12), choose $\lambda$ from the grid $\{0.25,0.5,1,2,4,8\}$ to make the median ex-ante volatility $\sqrt{w^{C\top}\Sigma_t w^C}$ closest to the median of $\sqrt{w^{*\top}\Sigma_t w^*}$ at $\gamma=5$ (the primary profile). "Risk-matched": the two targets take about the same total risk and differ in **which** risk they avoid.

### B3. Evaluation (exploratory)

- Policies: P2 and P3 with $w^C$ in place of $w^*$; all other settings frozen (δ = 0.25, fees, tax, contributions, the Phase 6 harness and its bootstrap). P0, P1 and P4 unchanged and not rerun.
- Block 𝓔; C₀ ∈ the Phase 6 grid; γ = 5 profile.
- Reported: ΔCE (CVaR minus MV version) with the Phase 6 simultaneous bands; turnover; the realized monthly 10% and 2.5% empirical ES of each policy's returns; maximum drawdown; the share of months the two targets differ by more than 0.10 in L1.
- **Mismatch disclosed:** the evaluation criterion is CRRA certainty equivalent, which the CVaR objective does not maximize. A lower CE for the CVaR version is not a failure of CVaR, and a lower realized ES is not a CE gain.

## 4. Validation before real data

| # | Check | Acceptance |
|---|---|---|
| V1 | ES formulas (normal, $t_\nu$ for ν ∈ {3, 5, 8, 30}) vs numerical integration of $\frac1\alpha\int_0^\alpha\mathrm{VaR}_u du$ | relative error < 1e-8 |
| V2 | Proposition A2 by Monte Carlo: data drawn from the forecast distribution | mean $Z_2$ within 3 MC s.e. of 0 |
| V3 | $Z_2$ size and power, $T=284$: correct model; normal forecasts of $t_3$ data | size 5% ± 1.5 pp; power reported |
| V4 | FZ0 strict consistency: expected loss on a grid of (v, e) for a known distribution | minimum at the true pair |
| V5 | RU LP: CVaR of the solution equals a brute-force sort of scenario losses; tie-break deterministic; dimension check | exact to 1e-9; identical reruns |
| V6 | Estimation error in $Z_2$: simulate 284 months of a GARCH(1,1)-t market, re-estimate annually, apply A2 p-values | measured size reported next to the result; if > 10%, $Z_2$ p-values are labelled as not size-correct |
| V7 | Hand case: $T=5$, two hits, known ES | $Z_1$, $Z_2$ to 1e-12 |

## 5. Decisions requested

1. **Level and mean:** ES at 97.5% (α = 2.5%, the Basel FRTB level), zero mean as in Phase 4. *Recommended.* Alternative: also α = 1% (2.8 expected exceedances; even less power).
2. **Backtest scope:** market $Z_2$ (decision rule A2) + FZ0 comparison of GARCH-N vs GARCH-t; industries descriptive. *Recommended.* Alternative: market only.
3. **CVaR tail:** β = 0.90 on the 60-month window. *Recommended.* Alternative: β = 0.95 (3 tail scenarios).
4. **λ rule:** risk-matched to γ = 5 on 𝒦 ex-ante volatility. *Recommended.* Alternative: calibrate λ by CE on 𝒦 bootstrap paths, like δ in Phase 6(g) (more comparable to how P3 was tuned, but uses realized outcomes on 𝒦 and costs about a day of computing).
5. **Scope of Part B:** P2 and P3 on 𝓔, exploratory, not added to the live record. *Recommended.* Adding CVaR accounts to the live record would change its approved scope and is left for later.

## 6. Literature

- Acerbi, C. & Székely, B. (2014). Backtesting expected shortfall. *Risk*, December.
- Fissler, T. & Ziegel, J. F. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics* 44(4), 1680–1707.
- Patton, A. J., Ziegel, J. F. & Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *Journal of Econometrics* 211(2), 388–413.
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3), 21–41.
- Gneiting, T. (2011). Making and evaluating point forecasts. *JASA* 106(494), 746–762 (ES is not elicitable alone).
- Basel Committee (2019). *Minimum capital requirements for market risk* (FRTB), MAR33: ES at 97.5%.

**To study more deeply:** elicitability and why it decides which forecasts can be compared with a loss function (Gneiting 2011; Fissler–Ziegel 2016); the RU proof that the auxiliary variable ζ recovers VaR at the optimum.
