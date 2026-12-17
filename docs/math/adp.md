# Robust targets and an approximate dynamic programming policy (P5)

> Status: **approved 2026-12-16** (decisions 1–5 as in §8, the recommended option each). RESEARCH_PLAN.md §1.5, §7.3 and §7.6. **Completed 2026-12-17:** results in `docs/results/adp.md`.
>
> **Evidence status: exploratory.** 𝓔 (2012-01 … 2023-09) has been used for H4/H5 and its results are known; 𝓗 is spent. Nothing here is added to the pre-registration, and no result here can confirm a hypothesis.
>
> **Numbers in this draft** were computed on 𝒦 (2000-02 … 2011-12, the calibration block) with a scratch script, except the dispersion figures in §6.3, which use the stored 𝓔 bootstrap. Batch a1 commits that script and must reproduce them.

## 0. Questions

- **Q-A (robust target).** The target $w^*$ treats the forecast $\hat\mu$ as if it were the true conditional mean. If it is replaced by a target that guards against forecast error, how do P2 and P3 change on 𝓔?
- **Q-B (ADP).** P3 trades on a fixed, symmetric band that ignores wealth, taxes and the remaining horizon. Does a rule derived from an approximate value function, in which the band depends on all three, do better than P3 and P2?

**What we already know, and what to expect:**

- On 𝒦, the certainty equivalent (CE) rises with the band width δ over the whole grid, and P2 (no band trades at all) is slightly above the best P3 (−84, paired s.e. 39). The calibration data favour **less** trading. Q-B may well return P2.
- P2 and P3 have a transfer coefficient near 0: the forecast barely reaches the portfolio. A new target can only act through the contributions and the few band trades.
- The CVaR target, the closest earlier experiment, gave 20 bands that all contained 0 (§6.3).

## 1. Setting

As in `policies.md` §0. At the decision time of path month $k$, $\mathcal F_k$ contains the account, decision prices, the contribution and $(\hat\mu,\Sigma)$ from the source month's origin. $\Sigma\succ0$ is the Ledoit–Wolf estimate (monthly units), $\Delta=\{w\ge0,\ \mathbf 1'w=1\}$, $N=49$, $\gamma=5$. Write $e=\mathbf 1/N$ and $P=I-\mathbf 1\mathbf 1'/N$, the projection onto $\{u:\mathbf 1'u=0\}$. $\|\cdot\|$ is the Euclidean norm.

---

# Part A. Robust target

## 2. Definition

$$U=\{\hat\mu+u:\ \mathbf 1'u=0,\ \|u\|\le\varepsilon\},\qquad w^{R}=\arg\max_{w\in\Delta}\ \min_{\mu\in U}\ \mu'w-\tfrac\gamma2 w'\Sigma w .$$

This is the plan's set $\{\hat\mu+Au:\|u\|\le\rho\}$ with $A=P$ and $\rho=\varepsilon$. The errors are restricted to $\mathbf 1'u=0$ because $\mathbf 1'w=1$: an error common to all assets shifts every portfolio's return equally and cannot change the choice.

**Proposition 1 (inner minimum).** $\min_{\mu\in U}\mu'w=\hat\mu'w-\varepsilon\|Pw\|$, and for $w\in\Delta$, $\|Pw\|=\|w-e\|=\sqrt{\|w\|^2-1/N}$.

*Proof.* For feasible $u$, $u'w=u'Pw\ge-\varepsilon\|Pw\|$ by Cauchy–Schwarz. Equality holds at $u=-\varepsilon Pw/\|Pw\|$, which is feasible (if $Pw=0$ any $u$ works). Since $\mathbf 1'w=1$, $Pw=w-e$, and $\|w-e\|^2=\|w\|^2-1/N$. ∎

So the robust problem is $\max_{w\in\Delta}\hat\mu'w-\varepsilon\|w-e\|-\frac\gamma2w'\Sigma w$: **a penalty on the distance to equal weight.**

**Proposition 2.** Let $\Sigma\succ0$, $\gamma>0$, $\varepsilon\ge0$.
(i) $w^R$ exists and is unique, and adding a constant to $\hat\mu$ does not change it.
(ii) $w^R=e$ if and only if $\varepsilon\ge\|P(\hat\mu-\gamma\Sigma e)\|$.

*Proof.* (i) The objective is continuous and strictly concave (a concave function minus a strictly convex quadratic) on a compact convex set; $c\mathbf 1'w=c$ is constant on $\Delta$. (ii) $e$ has all coordinates positive, so only $\mathbf 1'w=1$ binds there. By convex optimality, $e$ is the maximizer iff $P(\hat\mu-\gamma\Sigma e)$ lies in the subdifferential of $\varepsilon\|P\cdot\|$ at $e$, which is $\{v:\mathbf 1'v=0,\|v\|\le\varepsilon\}$. ∎

**What the choice of $A$ does.** A common alternative is $A=\Sigma^{1/2}$, with penalty $\kappa\sqrt{w'\Sigma w}$.

**Proposition 3 (why $A=\Sigma^{1/2}$ is not used).** Let $w^\kappa$ maximize $\hat\mu'w-\kappa\sqrt{w'\Sigma w}-\frac\gamma2w'\Sigma w$ on $\Delta$. Then $w^\kappa=w^*(\gamma')$, the ordinary mean–variance target with $\gamma'=\gamma+\kappa/\sqrt{(w^\kappa)'\Sigma w^\kappa}$.

*Proof.* $\Sigma\succ0$ and $0\notin\Delta$, so the objective is differentiable, with gradient $\hat\mu-\gamma'\Sigma w$ at $w=w^\kappa$. This is also the gradient at $w^\kappa$ of the problem with risk aversion $\gamma'$. Both problems are concave, so the same first-order condition is sufficient for both. ∎

It would only move the investor along the existing risk-aversion frontier. The set in §2 gives a different target.

**Proposition 4 (distributional robustness gives the same penalty).** Let $\hat Q$ be any distribution of the return vector $r$ with mean $\hat\mu$. Let $W_1$ be the order-1 Wasserstein distance with transport cost $\|x-y\|$ if $\mathbf 1'(x-y)=0$ and $+\infty$ otherwise. Then
$$\inf_{Q:\,W_1(Q,\hat Q)\le\varepsilon}\mathbb E_Q[r'w]=\hat\mu'w-\varepsilon\|Pw\|.$$

*Proof.* For any coupling with finite cost, $\mathbb E[(y-x)'w]=\mathbb E[(y-x)'Pw]\ge-\|Pw\|\,\mathbb E\|y-x\|$; taking the infimum over couplings gives "≥". Shifting all mass of $\hat Q$ by $-\varepsilon Pw/\|Pw\|$ costs $\varepsilon$ and attains it. ∎

*Scope:* this covers the expected-return term, with $\Sigma$ held at its estimate. A set that also perturbs the variance adds a penalty of the same type on the risk term (Blanchet, Chen & Zhou 2022 treat the mean–variance case). So a separate DRO policy for the mean would duplicate this one, and none is run.

## 3. How large is the forecast error?

The true conditional mean is never observed, but its distance from the forecast can be bounded. Let $r$ be next month's demeaned return vector, $\mu=\mathbb E[r\mid\mathcal F]$, and $\hat\mu$ the demeaned forecast.

**Proposition 5 (identified lower bound).** Assume finite second moments, $\hat\mu$ $\mathcal F$-measurable and $\mathbb E\|\hat\mu\|^2>0$. With $c=\mathbb E[\hat\mu'r]/\mathbb E\|\hat\mu\|^2$,
$$\mathbb E\|\hat\mu-\mu\|^2\ \ge\ (1-c)^2\,\mathbb E\|\hat\mu\|^2 .$$

*Proof.* $\mathbb E[\hat\mu'r]=\mathbb E[\hat\mu'\mu]$ by iterated expectations, so $\mathbb E[\hat\mu'(\hat\mu-\mu)]=(1-c)\mathbb E\|\hat\mu\|^2$. Apply Cauchy–Schwarz. ∎

On 𝒦, $\hat c=0.09$, with standard error 0.56 (i.i.d.) or 0.47 (Newey–West, 6 lags).

- **Point estimate:** the typical forecast error is at least 0.91 times the typical size of the forecast itself.
- **Precision:** poor. $c=1$ (a correctly scaled forecast) is about 1.9 standard errors away, and $c=0$ (no signal) is well inside the interval. **The data cannot set ε.**

**Choice of ε (modeling assumption, fixed in advance):** $\varepsilon_t=\kappa\|P\hat\mu_t\|$ with $\kappa=1$. This is the smallest radius at which $U$ contains the case "no differences in expected return between industries", which the evidence does not exclude. It also makes $\kappa$ unit-free.

**Effect on the target, 𝒦 averages** (computed without looking at any portfolio return):

| κ | effective number of assets $1/\|w\|^2$ | median $L_1$ distance to $w^*$ | median $L_1$ distance to equal weight | one-way target turnover per month | months exactly at equal weight |
|---:|---:|---:|---:|---:|---:|
| 0 ($w^*$) | 5.2 | 0 | 1.69 | 0.55 | 0% |
| 0.25 | 9.6 | 0.56 | 1.45 | 0.45 | 0% |
| 0.5 | 15.3 | 0.92 | 1.20 | 0.36 | 0% |
| **1** | **30.9** | **1.35** | **0.62** | **0.20** | **1%** |
| 2 | 45.8 | 1.67 | 0.00 | 0.03 | 76% |
| 4 | 47.4 | 1.69 | 0.00 | 0.01 | 92% |

**A confound to control.** The robust target sits between $w^*$ and equal weight. If it does better, the reason could be diversification alone, with the forecast irrelevant. So the **equal-weight target** ($\kappa=\infty$) is run as a control (§6.2). Only a gain over both $w^*$ and equal weight would suggest that the forecast is useful once its error is respected.

## 4. Computation

For $w\ne e$, $\|Pw\|=\min_{\tau>0}\frac12(\|Pw\|^2/\tau+\tau)$, and $\|Pw\|^2/\tau$ is jointly convex in $(w,\tau)$. So the problem is a one-dimensional convex minimization over τ, whose inner problem is an ordinary simplex QP with matrix $\gamma\Sigma+\frac\varepsilon\tau P$, solved by the existing `simplex_qp`.

- First test condition (ii) of Proposition 2, and return $e$ if it holds.
- **Certificate:** the Frank–Wolfe gap $g'w-\min_ig_i$, with $g$ the gradient of the (convex) negated objective at $w\ne e$, bounds the suboptimality. On all 143 months of 𝒦 and every κ above, the gap was at most $3\cdot10^{-10}$.

---

# Part B. The ADP policy (P5)

## 5. From the Bellman equation to a usable rule

### 5.1 Why not solve it exactly

The plan's formulation (§7.3) is $V_k(S)=\max_{\text{decisions}}\mathbb E[V_{k+1}(S')\mid S]$, $V_H=U(\text{after-tax wealth})$. The state holds 49 positions, the purchase lots of each, cash, the tax-year result and loss carry-forwards, as well as $(\hat\mu,\Sigma)$. No exact solution is feasible, and no known theorem gives the shape of the optimal region for this problem (`policies.md` §5). For small fixed costs, without taxes, contributions or signals, Altarovici, Muhle-Karbe & Soner (2015) find an ellipsoidal region around the frictionless target, and a cost effect inversely proportional to wealth. That is guidance, not a result about our case.

**Rollout** (simulating the future under P2 for each candidate decision) would carry an improvement guarantee over P2 under exact expectations. It is rejected on cost: one P2 path takes about 0.12 s, so 120 decisions × 2 or more actions × 50 or more simulated futures takes roughly 12 minutes per path, against the 102,000 paths per $C_0$ used in Phase 6.

### 5.2 The approximate value function

P5 chooses, each month, one trade from a fixed list, including no trade. It scores each by a **parametric approximation of its future value**.

**Candidates.** A candidate $d$ is either "no band trade" or a triple:

- a sell width $\delta_s$ and a buy width $\delta_b$, each from the Phase 6 grid $\{0.005,0.01,0.02,0.05,0.10,0.25\}$: sell if $w_i-w^*_i>\delta_s$, buy if $w^*_i-w_i>\delta_b$
- a tax filter: sell all such positions, or only those with no unrealized gain

That is $6\cdot6\cdot2+1=73$ candidates. Sizing and funding follow P3: trades go back to $w^*$, and buys are paid only from that month's sales. With $\delta_s=\delta_b$ and no filter, the candidate is exactly P3's trade. The plan warns against assuming a symmetric band; separate widths avoid that.

**Score.** For candidate $d$, let $w^d$ be the post-trade weights among holdings, before the contribution, $C(d)$ the fees and spread in EUR, and $\Delta T(d)$ the incremental provisional tax (the same calculation as P4's). With $W$ the pre-trade wealth:

$$J(d)=W\Big[a_{h_k}\,\hat\mu'w^d-h_k\,\tfrac\gamma2\,(w^d)'\Sigma w^d\Big]-C(d)-\lambda_k\,\Delta T(d),\qquad \hat d_k=\arg\max_dJ(d),$$

with ties going to the candidate with the fewest orders. The trades of $\hat d_k$ are executed, and contributions then follow P2's rule. All three terms are in EUR.

- **$h$: the benefit horizon in months** (the only tuned parameter), with $h_k=\min(h,H-k)$. The benefit of a better portfolio accrues while it is held, whereas the cost is paid once.
- **$a_h=\sum_{j=0}^{h-1}b_j$: forecast persistence.** $b_j$ is the pooled regression coefficient of $\hat\mu_{t+j}$ on $\hat\mu_t$ (demeaned), estimated once on 𝒦 and frozen.
- **$\lambda_k$: the true cost of paying tax early** (§5.3).

**Why persistence of the *forecast* is the right input.** If $\hat\mu_{t+j}$ is the true conditional mean at $t+j$, iterated expectations give $\mathbb E[r_{t+j+1}\mid\mathcal F_t]=\mathbb E[\hat\mu_{t+j}\mid\mathcal F_t]$. *Approximation:* this is taken to be $b_j\hat\mu_t$, with one coefficient for all assets.

On 𝒦, $b_j=1,\ 0.59,\ 0.51,\ 0.44,\ 0.40,\ 0.36,\ 0.30$ for $j=0,\dots,6$, and 0.05 at $j=12$. So $a_1=1$, $a_3=2.10$, $a_6=3.30$, $a_{12}=4.48$ and $a_{24}=5.07$. The forecast fades within a year, while the risk term keeps growing with $h$: long horizons trade mainly for risk reduction, short ones mainly for the signal.

**Approximations in $J$, all deliberate:**

- mean–variance in place of CRRA over each month
- sale proceeds not spent on buys are counted in $w^d$ as invested at $w^*$, where next month's plan sends them, and $C(d)$ includes 0.5% of them for the month out of the market (corrected before the first result, deviation D-015)
- only listed trades are considered, so the rule can miss better ones
- no drift and no later trades within the benefit horizon. Contributions also close gaps for free over time, so $J$ **overstates** the benefit of trading now, most at small $W$
- $\hat\mu$ at face value, as in P1–P4, although §3 suggests it is too large

Hence **no optimality claim**, and no guarantee that P5 beats P2 or P3. Tuning $h$ on simulated CE is what compensates, imperfectly, for these errors.

### 5.3 The cost of realizing a gain early

P4 charges the tax on a sale in full. But tax not paid now is paid at the end, so the true cost is only the return earned meanwhile on the deferred tax.

**Proposition 6.** Suppose a flat tax rate $\tau\in[0,1)$, no trading cost, and a position of value $V$ with cost basis $B$, which earns gross return $G$ until $T$ and is then sold. Compare holding it with selling now, paying $X=\tau(V-B)$ at once and reinvesting the rest in the same asset. Holding ends with $X(1-\tau)(G-1)$ more after-tax wealth.

*Proof.* Holding gives $VG-\tau(VG-B)=VG(1-\tau)+\tau V-X$. Selling gives $(V-X)\,(G(1-\tau)+\tau)$. The difference is $-X+X(G(1-\tau)+\tau)=X(1-\tau)(G-1)$. ∎

Discounting by $G$, the cost today is $\lambda X$ with $\lambda=(1-\tau)(1-1/G)$. With $\tau=0.19$ (the lowest savings-base rate in `frictions.yaml`) and $G=1.005^{H-k}$, $\lambda$ is 0.365 with 120 months left, 0.209 with 60, and 0.047 with 12. So charging the tax in full overstates this cost by a factor of 2.7 or more.

- **Modeling assumptions:** 0.5% per month growth, a round figure not fitted to any block; one flat rate in place of the progressive scale; payment at the sale, although the simulator collects it the following June.
- **Losses:** $\Delta T$ is negative only when there are gains in the current tax year to offset. The two-month rule is treated as in P4.

### 5.4 Properties

**Proposition 7.** Let $\Delta B$ be the largest increase of the bracket in $J$ over "no band trade", among the candidates. If $W\,\Delta B\le F$ and $\Delta T(d)\ge0$ for all $d$, P5 makes no band trade.

*Proof.* A candidate that trades places at least one order, so $J(d)-J(\text{none})\le W\Delta B-F\le0$, and ties go to "none". ∎

*Illustration:* on 𝒦, $w^*$ is worth 53 bp a month more than equal weight in forecast mean–variance units. Even that gap cannot repay a single €1 order within one month below about €190.

**How the trading region depends on the state** (by construction, not a theorem about the optimal region):

- **Wealth:** fees are fixed in EUR and benefits scale with $W$, so small accounts trade less.
- **Taxes:** gains raise $\Delta T$, and the filter lets P5 sell only positions without gains.
- **Time left:** $h_k$ and $\lambda_k$ both fall near $H$, which lowers the benefit and the tax cost together.

None of these effects needs an extra tuned parameter.

**$h=0$ is defined as P2.** P2 is therefore a member of the searched class.

### 5.5 Choosing $h$

$h\in\{0,1,3,6,12,24\}$, on 𝒦, with the Phase 6 calibration setting and its 500 common paths ($C_0=1{,}000$), and the existing rule (`evaluation.md` §6.1): the CE maximizer, then the least-trading member of its 2-s.e. tie set (smaller $h$ = less trading).

- The grid is fixed now and is not extended, even if the maximum is at an edge.
- The chosen configuration's CE is re-estimated on 500 fresh paths. This removes the simulation part of the selection bias, not the part due to 𝒦 being a single 143-month history.
- **If the rule picks $h=0$, that is a result:** within this class, the calibration data do not support trading beyond contributions. The best $h\ge1$ is then still run on 𝓔, labelled as *not selected*, so that Q-B has an out-of-sample answer.

---

## 6. Evaluation on 𝓔

### 6.1 Main comparisons

The Phase 6 confirmatory jobs are reused exactly (seed 20261120, 500 × 200 paths plus 2,000 point paths, 10 levels of $C_0$, primary costs). Each new policy is therefore paired path by path with the stored P2 and P3. P0 is re-run and must match the stored values exactly. The estimand is ΔCE in EUR of after-tax terminal wealth, with a 95% sup-t band over $C_0$:

1. P2 with $w^R$ − P2
2. P3 with $w^R$ − P3 (δ = 0.25, frozen)
3. P5 − P3
4. P5 − P2

Four exploratory comparisons, with no correction across them. That is stated next to the results, and all are logged.

### 6.2 Descriptive runs (2,000 point paths, no bands)

- κ = 0.5 and κ = 2
- the equal-weight control (κ = ∞), for P2 and P3
- the realized 𝓔 path: return, drawdown, turnover, and how often P5 trades

### 6.3 Power, stated in advance

| $C_0$ | bootstrap s.d. of P3 − P2 | CVaR-target band half-width, P2 / P3 |
|---:|---:|---:|
| 1,000 | 226 | 4,075 / 3,362 |
| 10,000 | 1,319 | 8,797 / 7,382 |
| 50,000 | 7,414 | 33,059 / 26,335 |

- **Comparisons 1–2** replace the target, as CVaR did, so half-widths of about €3,400–4,100 at $C_0=1{,}000$ are likely: 26–31% of the €13,000 paid in. Only very large effects could be detected.
- **Comparisons 3–4** keep the target. If P5 behaves like P3, the half-width at $C_0=1{,}000$ is about 2.5 × 226 ≈ €570, or 4% of the amount paid. They are more informative, but lose this advantage the more P5 trades.
- A band containing 0 will be reported as **inconclusive**, never as "no difference".

### 6.4 Cost

Phase 6 measured about 200 CPU-seconds per job for four policies, so about 2.4 hours on 12 cores for a similar run. P5 scores 73 candidates a month and will be slower. Batch a5 profiles it before launching.

## 7. Validation before any 𝓔 run

| check | passes if |
|---|---|
| V1 robust target | κ = 0 gives $w^*$; the switch to equal weight happens at Proposition 2's threshold; gap ≤ 1e-8; agrees with a general-purpose solver on small random cases |
| V2 equivalences | Propositions 3 and 4 hold numerically, on random inputs and discrete distributions |
| V3 robust target, planted truth | with a known $\mu$ and errors of known size, report true utility against κ. Required: κ = 0 is best when the error is 0. Where robustness starts to help is reported, not required |
| V4 tax cost | Proposition 6 matches the simulator's after-tax wealth for a hold and a sell-and-rebuy run (gain case, constant growth, zero fees, one bracket, tax paid at the sale) |
| V5 P5 decisions | $h=0$ equals P2 path by path; the chosen candidate equals a brute-force recomputation; Proposition 7(i) holds as a property test |
| V6 known solution | on a toy problem solved exactly by enumeration (2 assets, two-point returns, fixed fee, no tax, 4 periods, actions on a grid of 11 weights plus no trade, about 5 million leaves), no policy exceeds the exact value, with every policy restricted to the same actions (otherwise the bound need not hold). The optimality gaps of P2, P3 and P5 are reported, not required to be small |
| V7 no look-ahead | changing returns after the decision date leaves the decision unchanged |

A failed check stops the work and is reported.

## 8. Decisions requested

1. **Uncertainty set:** a ball on relative forecast errors (§2). *Recommended.* The alternative $\Sigma^{1/2}$ only changes risk aversion (Proposition 3).
2. **Radius:** κ = 1, fixed in advance, with 0.5, 2 and equal weight as descriptive runs. *Recommended*, because the data cannot set it (§3). Alternative: choose κ on 𝒦 by CE, as for δ.
3. **No separate DRO policy**, since it gives the same target (Proposition 4). *Recommended.*
4. **P5 form:** a value-function score with one tuned parameter (§5.2). *Recommended.* Alternative: search directly over separate buy, sell, wealth and tax band parameters. That is more flexible, but needs four or more parameters tuned on a single 143-month history.
5. **If calibration prefers P2**, still run the best $h\ge1$ on 𝓔, labelled as not selected (§5.5). *Recommended.* Alternative: stop Part B there.

## 9. What the results could and could not justify

- **Could:** a description of how much these two ideas change holdings, trading and CE under this project's frictions, with honest uncertainty.
- **Could not:** that P5 is optimal or near-optimal; that robust targets help in general; that a gain from $w^R$ comes from the forecast, unless it also beats equal weight; or any confirmatory claim.

## 10. Batches after approval

- **a1:** design-number script and the robust target, with V1–V2
- **a2:** V3
- **a3:** P5's score and decision rule, with V4, V5 and V7
- **a4:** toy exact solution (V6)
- **a5:** calibration of $h$ on 𝒦; freeze; profile
- **a6:** single logged run on 𝓔
- **a7:** results note, README and roadmap

## 11. References

"Checked" means the bibliographic data and the abstract-level claim were confirmed online on 2026-12-16; full texts were not read.

- Altarovici, Muhle-Karbe & Soner (2015), "Asymptotics for fixed transaction costs", *Finance and Stochastics* 19(2), 363–414. Checked.
- Blanchet, Chen & Zhou (2022), "Distributionally robust mean-variance portfolio selection with Wasserstein distances", *Management Science* 68(9), 6382–6410. Checked. Proposition 4 is proved here, not taken from it.
- DeMiguel, Garlappi, Nogales & Uppal (2009), "A generalized approach to portfolio optimization: improving performance by constraining portfolio norms", *Management Science* 55(5), 798–812. Checked. Norm constraints as a remedy for estimation error.
- Garlappi, Uppal & Wang (2007), "Portfolio selection with parameter and model uncertainty: a multi-prior approach", *Review of Financial Studies* 20(1), 41–81. Checked. The closest published form of Part A.
- Powell (2019), "A unified framework for stochastic optimization", *European Journal of Operational Research* 275(3), 795–821. Article and scope checked; issue and pages not. In its terms, P5 is a value-function approximation tuned by policy search.
- Goldfarb & Iyengar (2003), *Mathematics of Operations Research* 28(1), 1–38. Not checked again (marked [M] in `literature_review.md`).
- Bertsekas, *Dynamic Programming and Optimal Control*, for rollout and policy improvement. From memory, not checked.

**To study more deeply:** support functions and robust counterparts (Propositions 1 and 4), and the difference between approximating a value function and searching over policies (Powell).
