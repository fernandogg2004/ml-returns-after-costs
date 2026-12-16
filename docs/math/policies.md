# Phase 5 — Policies P0–P4: specification

> Status: **approved 2026-11-20**, including all nine decisions in §10.
> Implementation in the batches of §11.
> Binding sources: `docs/preregistration.md` §4 (policy rules), §5 (economic design) and §7 (selection rules), and `RESEARCH_PLAN.md` §7.2–7.7. Where this document makes a pre-registered rule concrete, it says so. Where it would change one, it says so and lists the change in §10.

## 0. Notation, units, information set

- **Assets.**
  - P1–P4 trade the $N=49$ industry ETFs, indexed by $i$.
  - P0 holds only the market ETF (`_MKT`).
  - Every asset is plan-eligible (prereg §1, *modeling assumption*).
- **Path month and source month.**
  - Path month $k=0,\dots,H-1$ ($H=120$ primary) takes its daily EUR returns from source month $m_k$.
  - The bootstrap resamples **whole months** (prereg §5). A month's bundle is its daily returns $r_{m}$, the forecast $\hat\mu_m$ (Phase 3, `forecasts.parquet`, origin $m-1$) and the risk forecast $\hat\Sigma_m$.
  - $\hat\Sigma_m$ is the Ledoit–Wolf estimate from the 60 **EUR** months ending at $m-1$, for every origin $m-1\ge$ 2003-12 (**deviation D-007**, 2026-11-20). For the 47 origins 2000-01 to 2003-11, where no 60-month EUR window exists, it uses the 60 USD months (option A, `risk_models.md`). Those origins lie only in the calibration period 𝒦; the evaluation period ℰ is fully EUR. *Originally:* USD for all origins (option A), replaced after the pre-specified check in §7 failed.
  - Everything is in **monthly** units: $\hat\mu$ in 1/month, $\hat\Sigma$ in 1/month².
- **Decision timestamp** for path month $k$: the close of the last trading day of month $k-1$ (for $k=0$, see §5).
- **Information set** $\mathcal F_k$ at that point:
  - the account state (cash $c$, lots, trade log, so also the provisional tax state)
  - the decision-time prices $P_i$
  - the contribution $a$ (deterministic, plan §7.1)
  - $(\hat\mu_{m_k},\hat\Sigma_{m_k})$, which use data up to source month $m_k-1$ only
  - **Not included:** any return of month $k$.
  - **Leakage argument:** the bundle pairs each forecast with the month it forecasts, exactly as in the walk-forward. The holdings carried into month $k$ come from earlier path months whose returns the investor has already seen. No realized future quantity enters the decision.
- **Wealth at decision time:**
  - $V_i = P_i\,n_i$ is the mark-to-mid value of the holding in asset $i$ ($n_i$ units), and $V=\sum_i V_i$.
  - $W = V + c + a$ is the wealth available for month $k$, counting the contribution that arrives on calendar day 1.
  - Pre-trade weights are $w^-_i = V_i/W$.
- **Execution** follows `simulator.md` §2:
  - regular orders: sells, then buys, at the close of the first trading day, fee $F$
  - plan instalments: at the plan day close, fee $F_{plan}$, all-or-nothing, units floored to 4 decimals
  - spread $s$ (`frictions.yaml`, S1 primary)
  - minimum order €1
  - **Orders are sized with decision-time prices.** Execution prices differ, so sizing error is part of the model, not a bug. Residual cash carries over to the next month.

## 1. The common target

**Pre-registered (prereg §4):**
$$w^*_m(\gamma)=\arg\max_{w\in\Delta_N}\ \hat\mu_m^\top w-\tfrac\gamma2\,w^\top\hat\Sigma_m w,\qquad \Delta_N=\{w\ge0,\ \mathbf1^\top w=1\}.$$

**Lemma 1 (existence, uniqueness, level invariance).**
- If $\hat\Sigma_m\succ0$, then $w^*_m$ exists and is unique.
- Replacing $\hat\mu$ by $\hat\mu+c\mathbf1$ leaves it unchanged.

*Proof.* The objective is continuous and strictly concave (its Hessian is $-\gamma\hat\Sigma\prec0$), and $\Delta_N$ is compact and convex, so the maximizer exists and is unique. On $\Delta_N$, $c\mathbf1^\top w=c$ is constant. ∎
- **When the condition holds:** Ledoit–Wolf with the scaled-identity target and shrinkage $\delta>0$ gives $\hat\Sigma\succeq\delta\bar\sigma^2 I\succ0$. In Phase 4, $\delta\approx0.11$ throughout, so the condition holds.
- **Consequence:** only cross-sectionally *relative* forecasts matter, which is why the demeaned target of prereg §2 is valid.
- **This needs full investment.** Any policy that may hold cash at will loses the invariance (§6, P4).

**Lemma 2 (stability under forecast error).** For $\hat\mu^{(1)},\hat\mu^{(2)}$ with the same $\hat\Sigma\succ0$:
$$\|w^{(1)}-w^{(2)}\|_{\hat\Sigma}\le \tfrac1\gamma\,\|\hat\mu^{(1)}-\hat\mu^{(2)}\|_{\hat\Sigma^{-1}},\qquad
\|w^{(1)}-w^{(2)}\|_2\le\frac{\|\hat\mu^{(1)}-\hat\mu^{(2)}\|_2}{\gamma\,\lambda_{\min}(\hat\Sigma)}.$$

*Proof.*
1. **Optimality conditions.** The variational-inequality conditions are $(\gamma\hat\Sigma w^{(j)}-\hat\mu^{(j)})^\top(v-w^{(j)})\ge0$ for all $v\in\Delta_N$. Put $v=w^{(2)}$ in the first and $v=w^{(1)}$ in the second, and add. This gives $\gamma\,\Delta w^\top\hat\Sigma\Delta w\le\Delta\mu^\top\Delta w$.
2. **First bound.** Apply Cauchy–Schwarz in the $\hat\Sigma$ inner product: $\Delta\mu^\top\Delta w=(\hat\Sigma^{-1/2}\Delta\mu)^\top(\hat\Sigma^{1/2}\Delta w)$.
3. **Second bound.** Use $\Delta w^\top\hat\Sigma\Delta w\ge\lambda_{\min}\|\Delta w\|^2$. ∎

- This is the constrained, global version of plan §7.6's $\hat w-w^*=\lambda^{-1}\Sigma^{-1}\varepsilon$, which holds only without constraints.
- **Locally**, if the active set does not change, $\Delta w=\gamma^{-1}Z(Z^\top\hat\Sigma Z)^{-1}Z^\top\Delta\mu$, where the columns of $Z$ span $\{d:\mathbf1^\top d=0,\ d_i=0\ \forall i\notin\text{support}\}$.
- **Use:** Lemma 2 bounds the turnover that forecast noise induces. It is reported as a diagnostic, $\|w^*_{m}-w^*_{m'}\|$ across consecutive source months.
- **Precomputation:** $w^*$ depends only on $(\hat\mu_m,\hat\Sigma_m,\gamma)$, not on holdings. It is computed once per source month and $\gamma$ (284 × 3 QPs), and then reused on every path.

## 2. P0 — passive savings plan (pre-registered)

- **Month 0:** a regular buy of $C_0$ in `_MKT`, sized $C_0-F$ so that the order and its fee fit $C_0$.
- **Every month:** a plan instalment of $a$ in `_MKT`.
- P0 never sells before $T$. At $T$: terminal liquidation (`simulator.md`).

**Proposition 1 (P0 is admissible, so the admissible policy set is non-empty).** Assume:
- (A1) $a>0$
- (A2) every simulated daily return is $>-1$, and the price ratio between any two days of the same month is bounded below by $\rho>0$
- (A3) the market ETF is the only asset P0 holds
- (A4) $F_{plan}=0$, or $a>F_{plan}$

Then:
- (i) P0 never needs a forced sale and pays no tax before $T$.
- (ii) If $a\rho(1-s)/(1+s) > F+P_{T}\,10^{-4}$, then $W_T>0$, where $P_T$ is the final price (the $10^{-4}$ term bounds the 4-decimal unit-rounding loss of the last instalment).

*Proof.*
- **(i)** Tax arises only from realized results, and P0 has no sale before $T$. Accumulating ETFs pay no distributions (`frictions.yaml`). So every annual base before $T$ is 0, no tax is due, and the forced-sale rule is never triggered.
- **(ii), step 1: the last instalment alone.** Bought in month $H-1$, it has mid value at $T$ of at least $(a-P\,10^{-4})\rho/(1+s)$. So the proceeds of the terminal sale satisfy $\Pi\ge(1-s)V_T>F$.
- **(ii), step 2: the tax bound.** The terminal tax satisfies $\text{tax}\le\tau_{\max}(\Pi-F-\text{cost})^+\le\tau_{\max}(\Pi-F)$ with $\tau_{\max}=0.30<1$, so $W_T=\Pi-F-\text{tax}\ge(1-\tau_{\max})(\Pi-F)>0$.
- **(ii), step 3:** cash never goes negative, which the simulator enforces. ∎
- **Size of the condition:** with $a=100$, $F=1$ and $s\le 21$ bp, (ii) needs $\rho\gtrsim0.0101$, a monthly fall of more than 98.9%. Historical monthly ratios in the data are far above this.
- **Scope:** this proves non-emptiness only (plan §7.2). It is **not** admissibility of P1–P4. Those can sell, owe tax and be forced to sell, so $W_T\le0$ is possible in principle. The simulator reports it, never clips it (`run_path` flags `violation`).

## 3. P1 — naive monthly rebalancing (pre-registered)

- **Every month (month 0 included), regular orders take the holdings to $w^*$:**
  1. Sell $n_i-w^*_iW'/P_i$ units of each overweight asset.
  2. Buy $w^*_iW'-V_i$ EUR of each underweight asset.
  - Orders below €1 are skipped.
  - $W'=W-F\cdot n_{orders}-s\sum_i|\text{trade}_i|$ is the wealth net of this month's costs. It is solved by fixed-point iteration on $n_{orders}$.
    - *As implemented (batch (c2)):* for fixed $n$, the map $W'\mapsto W-Fn-s\sum_i|w^*_iW'-V_i|$ is a contraction with rate $s<1$, so it has a unique fixed point.
    - The outer iteration on $n\in\{0,\dots,N\}$ stops when $n$ repeats, or when a cycle appears, in which case it takes the larger count. It therefore always terminates.
    - *Correction:* the draft claimed the iteration was monotone. That was not proved, and the code does not rely on it.
- **Contributions** go through the same regular orders. P1 uses **no plans**. This is the literal reading of prereg §4 ("regular orders").
  - *Flagged:* a P1 variant that buys through plans is not pre-registered and is not run in the confirmatory set.
- **Role:** P1 is the naive comparator for H5. Its large fee load at small $C_0$ is the point of the comparison, not a defect.

## 4. P2 — contributions only (pre-registered; plan §7.5)

- **Every month**, the plan allocation $b\in\mathbb R^N$ (EUR) solves
$$\min_{b\ge0,\ \mathbf1^\top b=A}\ \tfrac12(b-d)^\top\hat\Sigma(b-d),\qquad d=w^*(V+A)-V_{vec},$$
  - $A=c+a-F_{plan}\,n_{plan}$ is the cash the plan can spend. Unlike plan §7.5, it includes carried cash and plan fees, so the budget closes exactly.
  - $n_{plan}=\#\{i:b_i\ge1\}$, solved by the same fixed-point step as P1. With $F_{plan}=0$ there is no iteration.
  - Instalments below €1 are set to 0, and their amount is re-spread by re-solving on the remaining support. This is a *finite loop*: the support only shrinks.
- **Month 0:** $C_0$ is invested by regular orders to $w^*$ (prereg §4). The month-0 contribution goes through the plan rule.
- **P2 never sells** before $T$.

**Proposition 2 (water-filling, $\hat\Sigma=I$).** The solution is $b_i=\max(0,d_i-\nu)$, with a unique $\nu$ given by $\sum_i\max(0,d_i-\nu)=A$, for $A>0$.

*Proof.*
1. **KKT is exact here.** The problem is a strictly convex QP with linear constraints, so KKT is necessary and sufficient (no constraint qualification is needed beyond linearity), and the minimizer is unique.
2. **Stationarity:** $b-d+\nu\mathbf1-\eta=0$, with $\eta\ge0$, $b\ge0$ and $\eta_ib_i=0$.
3. **If $b_i>0$:** then $\eta_i=0$, so $b_i=d_i-\nu$.
4. **If $b_i=0$:** then $\eta_i=\nu-d_i\ge0$.
5. **Both cases** give $b_i=\max(0,d_i-\nu)$.
6. **Uniqueness of $\nu$:** $\varphi(\nu)=\sum_i\max(0,d_i-\nu)$ is continuous and non-increasing. It is strictly decreasing on $\{\nu<\max_id_i\}$, tends to $+\infty$ as $\nu\to-\infty$, and equals 0 at $\max_id_i$. So $\varphi(\nu)=A>0$ has exactly one root. ∎

- **General $\hat\Sigma$:** the problem is the $\hat\Sigma$-metric projection of $d$ onto the scaled simplex $A\Delta_N$. There is no closed form. It is solved numerically (§8) and tested against the $\Sigma=I$ water-filling formula and against KKT residuals.

## 5. P3 — no-trade band (pre-registered; δ chosen on 𝒦)

**Every month, with $w^-$ the pre-trade weights:**
1. **Band sells (regular).** For each $i$ with $w^-_i-w^*_i>\delta$: sell down to $w^*_iW/P_i$ units.
2. **Band buys (regular).** For each $i$ with $w^*_i-w^-_i>\delta$: buy up to $w^*_iW$.
   - These are funded **only** by the estimated proceeds of step 1, net of fees. If the proceeds fall short, the buys are scaled down pro rata.
   - **Concretization:** the prereg says "back to $w^*_i$" but leaves the funding open. Pro-rata scaling keeps the band trades self-financing.
3. **Contributions:** P2's QP, applied to the post-band holdings (prereg: "contributions as in P2").

**Month 0:** as P2.

**Limits:**
- $\delta\to\infty$ gives P2 exactly.
- $\delta=0$ trades every deviation (P1-like trading, with contributions via plans).

**Grid for $\mathcal K$ (proposed, fixed before any calibration run):** $\delta\in\{0.005, 0.01, 0.02, 0.05, 0.10, 0.25\}$, 6 configurations.

**Theory (citations, not claims).** With fixed costs, the optimal continuous-time policy is of impulse type: no trade inside a region, and a jump to an *interior* target when the boundary is hit (Korn 1998; Øksendal & Sulem 2002 for CRRA with one asset; Liu 2004 for CARA with several assets).
- **Not known to apply here:** no result covers CRRA, $N=49$, taxes and scheduled plans together.
- **So P3 is a restricted policy class.** It is not an approximation of the optimum with a known error.
- **Do not assume** the band is symmetric or the same for every asset (plan §7.3). A common $\delta$ is a *simplicity choice* for the policy class.

## 6. P4 — single-period MIQP (pre-registered; plan §7.4)

**Decision variables (EUR and units), for each $i$:**
- $p_i\ge0$: plan buy
- $r_i\ge0$: regular buy, ex fee
- $x_{ik}\in[0,\ell_{ik}]$: units sold from FIFO lot $k$, with $u_i=\sum_kx_{ik}$
- binaries: $\delta^p_i,\delta^r_i,\delta^s_i$ (trade indicators), $z_i$ (held after trading), $y_{ik}$ (FIFO order)
- $t\ge0$: tax epigraph variable

**Accounting (at decision prices, exact identities):**
- Post-trade holding: $v_i^+=V_i-P_iu_i+p_i+r_i$.
- Post-trade cash: $c^+=c+a+\sum_i\big[(1-s)P_iu_i-F\delta^s_i\big]-\sum_i(r_i+F\delta^r_i)-\sum_i(p_i+F_{plan}\delta^p_i)-s\sum_i(p_i+r_i)$.
  - The last term is the spread on buys: a buy of $e$ EUR gets $e/(1+s)$ of mid value, which is approximately $e(1-s)$; this first-order spread treatment is an *approximation*, with an error of order $s^2$.
  - *As implemented (batch (e)), and exact:* $p_i,r_i$ are the **mid values** bought, and their cash cost is $(1+s)(p_i+r_i)$, exactly as the engine charges. There is no approximation. The order passed to the engine is $e=(1+s)\,p_i$.
  - All money constants are explicit parameters (the €1 minimum order, the cash-band floor and $P_{\min}$), so the homogeneity test can scale every EUR quantity.
  - SCIP enforces constraints to an absolute $10^{-6}$ in fractions of $W$. Reported orders are clipped to holdings and to $\ge0$, and the reported objective is recomputed exactly from them. $w^\top\hat\Sigma w$ uses $\hat\Sigma/\bar\sigma$ ($\bar\sigma$ the mean variance), which keeps that tolerance small relative to the risk term.
- Post-trade weight: $w_i=v^+_i/W$.

**Objective (dimensionless, per month):**
$$\max\ \hat\mu^\top w-\tfrac\gamma2 w^\top\hat\Sigma w-\frac{F\sum_i(\delta^s_i+\delta^r_i)+F_{plan}\sum_i\delta^p_i+s\big(\sum_iP_iu_i+\sum_i(p_i+r_i)\big)}{W}-\frac{t-T_0}{W}.$$

**Dimension check:**
- $\hat\mu^\top w$ is in 1/month, and so is $w^\top\hat\Sigma w$ (a variance per month).
- Costs and taxes are EUR divided by EUR.
- The two are mixed *by design*: the single-period problem charges a one-off cost against one month of expected return (plan §7.4).
- **Consequence:** P4 trades only when one month's expected gain exceeds the full round-trip cost. *Empirical hypothesis:* P4 will trade little beyond the free plan buys. A cost-amortization factor would be a different policy, a deviation, and is **not** proposed.

**Constraints:**
1. **Order indicators and minimums:**
   - $p_i\le M\delta^p_i$, $p_i\ge\delta^p_i$ (the €1 minimum)
   - $r_i\le M\delta^r_i$, $r_i\ge\delta^r_i$
   - $u_i\le n_i\delta^s_i$, $(1-s)P_iu_i\ge\delta^s_i$
   - with $M=W$
2. **No round trips within the month:** $\delta^s_i+\delta^p_i\le1$ and $\delta^s_i+\delta^r_i\le1$.
3. **Full investment:** $0\le c^+\le\varepsilon_c$, with $\varepsilon_c=\max(1, 0.001W)$ EUR. This keeps Lemma 1's level invariance up to a term of at most $\varepsilon_c/W\cdot|\bar\mu|$.
4. **Plan budget:** $\sum_i(p_i+F_{plan}\delta^p_i)\le c+a$. Plans are funded only by cash known at decision time; sale proceeds fund regular buys only (§9, S-1).
5. **Cardinality and minimum position:** $v^+_i\le Wz_i$, $v^+_i\ge P_{\min}z_i$, $\sum_iz_i\le K$.
6. **FIFO (incremental formulation):**
   - $x_{ik}\ge\ell_{ik}y_{ik}$ and $x_{i,k+1}\le\ell_{i,k+1}y_{ik}$
   - so lot $k+1$ is touched only after lot $k$ is exhausted. This is exact FIFO.
7. **Immediate tax** (plan §7.4; exact under the stated provisional state):
   - The result of the sale of $i$ is $G_i=\sum_kg_{ik}x_{ik}-F\delta^s_i$, with $g_{ik}=(1-s)P_i-\kappa_{ik}$, where $\kappa_{ik}$ is the per-unit cost of lot $k$ including its buy fee. The fee of a sale reduces its result (`tax_scope.md` §2).
   - **Provisional two-month treatment (an *approximation*, conservative):**
     - If asset $i$ was bought in the two months before the decision, its loss slices are treated as non-deductible now: $g_{ik}$ is replaced by $\max(g_{ik},0)$, which is linear because $g_{ik}$ is data.
     - The exact treatment is applied later, offline, by the tax engine.
   - **Epigraph of the progressive scale.** $T(x)=\max\big(0,\max_j(\tau_jx-\beta_j)\big)$ is the convex, piecewise-linear savings scale (`frictions.yaml`). Impose $t\ge\tau_j(B+\sum_iG_i-CF)-\beta_j$ for every bracket $j$ (intercepts $\beta_j$ from the scale), and $t\ge0$.
     - $B$ is the provisional year-to-date recognized result (from `two_month.replay` on the log so far).
     - $CF$ is the carryforward available this year.
     - $T_0=T(B-CF)$.
   - Because the objective penalizes $t$ and $T$ is non-decreasing, $t=T(B+\sum G-CF)$ at the optimum. So $t-T_0$ is exactly the incremental tax of this month's sales under the provisional state.
   - *Not modeled:* the value of future carryforwards or deferrals. That belongs to the dynamic problem (plan §7.4).
8. **No-rebuy switch (prereg), when on:** $\delta^p_i=\delta^r_i=0$ for every asset with a loss-realizing sale in the previous two months. This avoids triggering a posterior-repurchase deferral.

**Month 0:** P4 is solved with $V=0$, giving regular buys for $C_0$ and a plan for $a$.

**Grid for $\mathcal K$ (proposed):** $K\in\{5,10,49\}$, $P_{\min}\in\{€0, €100\}$, no-rebuy $\in\{\text{off},\text{on}\}$: 12 configurations.

**Report** $K(C)$, the realized number of positions, against the heuristic $\mathrm{clamp}(\lfloor W/P_{\min}\rfloor,1,K)$ (plan §7.4).

**Lemma 3 (P4 nests P2's feasible set).** With $\delta^s=\delta^r=0$ forced, the feasible set of P4 contains P2's allocation (if $P_{\min}=0$ and $K=49$).
- P4 maximizes a different objective, so this does **not** imply that P4 has a higher CE than P2.
- There is no ordering claim between policies (plan §1.4 H5 note).

## 7. Benchmarks and diagnostics (not confirmatory)

- **Kelly (second order):** $w^*$ with $\gamma=1$ (prereg §4).
  - This is an *approximation* of $\mathbb E\log(1+w^\top R)$. It breaks down for large losses, concentrated weights and fat tails (GARCH-t gave $\nu\approx7.75$ in Phase 4).
  - **With demeaned forecasts it is a relative-tilt portfolio, not true growth-optimal Kelly**, since that needs absolute means. Reported as a labelled benchmark only.
- **Value of information (plan §1.3).** Every active policy is also run with the zero forecast (model M0, $\hat\mu\equiv0$, the same $\hat\Sigma$). M0 is in the pre-registered model list, so this adds no new model.
  - Its difference with the LightGBM run, $\Delta^{ML}_j(C)=CE(P_j,\text{M5})-CE(P_j,\text{M0})$, isolates the forecasts' contribution from the risk-based tilt.
  - **Without it,** $\Delta(C)$ vs P0 mixes three things: the ML signal, the low-volatility tilt of the long-only minimum-variance part of $w^*$, and the industry-vs-market choice.
  - **Reported as secondary** (prereg §6).

**Proposition 3 (VOI ≥ 0 for optimal policies only).** Let $\Pi(\mathcal I)$ be the set of policies adapted to $\mathcal I$. If $\mathcal I_{base}\subseteq\mathcal I_{ML}$ and the actions, costs and dynamics are the same under both, then $\Pi(\mathcal I_{base})\subseteq\Pi(\mathcal I_{ML})$, so $\sup_{\Pi(\mathcal I_{ML})}\mathbb EU\ge\sup_{\Pi(\mathcal I_{base})}\mathbb EU$. ∎
- **It does not apply to P1–P4.** They are fixed rules, not suprema, so $\Delta^{ML}_j<0$ is possible and is a finding, not a contradiction (plan §1.3, "empirical counterpart").
- **Option A check under long-only (Phase 4 open item).** For origins 2004-01 to 2011-12 (𝒦 ∩ EUR availability), $\gamma=5$, M5:
  - Compute $w^*$ with the USD $\hat\Sigma$ and with the EUR $\hat\Sigma$ (60 EUR months).
  - Report the median and 90th percentile of $\|w^*_{USD}-w^*_{EUR}\|_1\in[0,2]$, and the implied P1 turnover difference.
  - **Pre-specified rule (proposed):** if the median is ≤ 0.25, keep option A. Otherwise stop and bring the switch to EUR $\hat\Sigma$ for 2004+ to you as a deviation.
  - **Result (run `a2376cf`, 2026-11-20):** median L1 **0.422**, 90th percentile 0.673, target turnover 0.536 (USD) vs 0.524 (EUR) over 96 months. **The rule fails.** You chose EUR $\hat\Sigma$ from origin 2003-12 (D-007, §0).
  - **Why the gap is systematic** (*approximation*, first order in returns). If $r^{EUR}_i\approx r^{USD}_i+f$ with a common currency return $f$, then $\Sigma_{EUR}\approx\Sigma_{USD}+c\mathbf1^\top+\mathbf1c^\top+\sigma_f^2\mathbf1\mathbf1^\top$, with $c_i=\operatorname{Cov}(r^{USD}_i,f)$. On the simplex, $w^\top\Sigma_{EUR}w=w^\top\Sigma_{USD}w+2c^\top w+\sigma_f^2$, so the EUR target equals the USD target with forecasts shifted by $-\gamma c$. That shift is a tilt toward industries that hedge the investor's currency risk. The approximation drops the cross-product term $r^{USD}_if$.
  - It uses 𝒦 only, before any Layer-C run.

## 8. Numerical methods (routine choices, to be tested)

- **Simplex QPs** (the target $w^*$, and P2's allocation, which is a scaled simplex):
  - accelerated projected gradient (FISTA, Beck & Teboulle 2009) with Euclidean projection onto the simplex (sort-based, Duchi et al. 2008), and step $1/L$ with $L=\gamma\lambda_{\max}(\hat\Sigma)$ for the target and $L=\lambda_{\max}(\hat\Sigma)$ for P2, using the eigenvalues of $\hat\Sigma$ from `eigh` (no inverse)
  - termination on a **KKT certificate**: the stationarity residual on the support, and complementary slackness off it, $\le10^{-10}$ relative
    - *As implemented (batch (a)):* the Frank–Wolfe gap $g(x)=\nabla f^\top x-\text{total}\cdot\min_i\nabla_i f\ge f(x)-f^*$. It is zero exactly when the KKT conditions hold, and it is required to be $\le10^{-10}\,(\lambda_{\max}\text{total}^2+\|q\|_\infty\text{total})$. One number certifies both conditions.
  - tested against water-filling ($\Sigma=I$), against brute-force small cases, and against Lemma 2
  - This adds no new dependency.
- **MIQP:** a branch-and-bound solver is needed. scipy's HiGHS solves MILP and continuous QP, but not MIQP. **Proposal:** SCIP through `pyscipopt` (open source; licence to verify at install).
  - Settings: an optimality gap of $10^{-4}$, and a time limit per solve that is reported and counted.
  - When the time limit binds, report the incumbent and the dual bound. Lobo, Fazel & Boyd (2007) use the relaxation bound the same way.
  - Tested on small instances against brute-force enumeration of the binaries.
- **Computational budget gate (before any P4 calibration):**
  - P4 needs one MIQP per path and month. Exact FIFO adds binaries per lot, and monthly plans create a lot per asset per month.
  - At the pre-registered P4 fallback ($B=100$, $M=100$, $H=120$), the count is about $1.2\times10^6$ solves per $C_0$ grid point and scenario, so $1.2\times10^7$ over the 10-point grid.
  - **This is very likely infeasible.** The implementation will **benchmark first**, and you will decide any reduction (budget, or lot aggregation, which is an approximation). Any reduction is logged as a deviation before calibration.
  - **Benchmark result (run `4004550`, 2026-11-20; `experiments/phase5/benchmark_p4_run1.log`).** $N=49$, 10 held assets:
    - 1 lot per asset: 1–2 s, optimal
    - 12 lots: 14–15 s, stopped at the $10^{-4}$ gap
    - 60 lots: **no feasible solution within 60 s**. The run then crashed, because `solve_p4` assumed a solution exists.
    - Projection at the pre-registered budget: about 21 CPU-days (cheapest case) to over 200 CPU-days per $C_0$ point.
    - **The pre-registered P4 design is infeasible.**

### 8a. P4 as an exploratory policy (deviation D-008, approved 2026-11-20)

**Confirmatory families (replacing prereg §6 for P4):**
- H4 = {P2, P3} vs P0, with sup-t bands at level $1-0.05/2$ each (Bonferroni over 2).
- H5 = {P3} vs P1, at level $0.95$.
- **P4 makes no confirmatory claim.** It is reported with nominal bands, labelled exploratory.

**Approximation A-1 (lot buckets).** For P4's decision only, consecutive FIFO lots of an asset are merged into at most $L_{\max}=4$ buckets of (nearly) equal units.
- Each bucket keeps its total units and total cost, so its unit cost is the units-weighted average.
- The merge keeps the FIFO order of buckets. Selling a whole bucket realizes exactly the same result as selling its lots.
- Selling **part** of a bucket uses the bucket's average cost instead of the FIFO cost of its first lots. The error is bounded by (units sold) × (max − min unit cost within the bucket).
- **The simulator's tax engine still uses the exact lots and FIFO**, so only P4's *decision* is approximate, never the tax it pays.

**No-solution fallback.** If SCIP returns no feasible point within the time limit, the month uses P2's rule (contributions only), which is always feasible. Each fallback is counted and reported.

**Budget (pre-specified):**
- Time limit 20 s per solve, gap $10^{-4}$.
- Evaluation: $B=20$, $M=20$ at $C_0\in\{1{,}000,\ 10{,}000,\ 50{,}000\}$, primary configuration only.
- Calibration on $\mathcal K$: the 12-configuration grid at $C_0=1{,}000$, on $M=20$ bootstrap paths.
- **Re-benchmark rule:** benchmark at $L_{\max}=4$ first. If the projected wall time of evaluation plus calibration on 12 cores exceeds 72 h, halve $B$ and $M$ to 10. Report which branch applied.
- **Re-benchmark result (run `e0dd08a`, `experiments/phase5/benchmark_p4.yaml`):**
  - median 10 s, maximum 20 s (the limit), projected **40 h ≤ 72 h**, so **$B=M=20$ applies**
  - with 10 held assets: 2–12 s, mostly optimal
  - with 49 held assets and ≥ 12 lots: all 12 instances hit the limit; 4 had no feasible point (P2 fallback), and the others report a relative gap of about 100% (small objectives, so this measure is coarse)
- **Decision (2026-11-20):** keep the grid $K\in\{5,10,49\}$ unchanged. For every P4 configuration and run, report:
  - the share of time-limited solves
  - the number of P2 fallbacks
  - the distribution of absolute and relative gaps

  At $K=49$, P4's decisions are often time-limited incumbents, not near-optimal solutions. That is part of the finding.

## 9. Proposed simulator change (needs approval)

- **S-1, plan reserve.** Regular buys are trimmed to $c-\sum(\text{month's plan}+F_{plan})$ instead of to $c$. Today a regular buy funded by sale proceeds that come in below estimate can consume the plan's cash. The all-or-nothing rule then skips the **whole** plan, which no sensible investor would allow.
- **Modeling assumption:** the investor protects the instalment.
- **Effect on P0:** none, since P0 makes no regular buys after month 0.
- **Amendment:** this would amend `simulator.md` §2, step 3.

## 10. Decisions requested

1. **P1 contributions through regular orders, no plans** (literal prereg reading, §3).
2. **P3 band buys self-financed pro rata** (concretization of "back to $w^*_i$", §5).
3. **Grids:** P3 $\delta$ (6 values) and P4 $(K,P_{\min},\text{no-rebuy})$ (12 configurations), fixed now.
4. **P4 details:**
   - the cash band $\varepsilon_c$
   - the plan budget limited to known cash
   - the conservative provisional two-month treatment
   - no cost amortization
5. **Solvers:** in-house FISTA + KKT certificate for the simplex QPs, and SCIP (`pyscipopt`) for the MIQP, a new dependency.
6. **P4 budget gate:** benchmark first, then decide any reduction with you.
7. **Option A check:** the rule and threshold (median L1 ≤ 0.25) in §7.
8. **Value-of-information runs with M0** as a secondary analysis (§7).
9. **Simulator change S-1** (§9).

## 11. Validation protocol and acceptance tests (implementation batches)

1. **Target QP:**
   - KKT certificate on every solve
   - agreement with a brute-force active-set enumeration for $N\le6$
   - Lemma 1 invariance ($\hat\mu+c\mathbf1$)
   - Lemma 2's bound, as a property test with `hypothesis`
2. **P2 QP:** water-filling for $\Sigma=I$ (Proposition 2); budget equality to the cent; KKT; the €1-minimum loop terminates.
3. **Policies on the simulator:**
   - P0 identity: the frictionless test already exists.
   - P2 never sells, and the plan is never skipped.
   - P3 at $\delta=\infty$ equals P2, path by path.
   - P1 makes no plan instalments.
   - Every policy is cash-feasible on random paths.
   - Information-set test: perturbing month-$k$ returns does not change month-$k$ decisions.
4. **MIQP:**
   - brute force on small instances
   - immediate tax equal to `liquidate` on the resulting trades, for hand-built lots, including a two-month case
   - the dimensional check of the objective
   - Lemma 3 feasibility
5. **Determinism:** the same seed gives identical decisions, and solver tolerances are recorded per run.

**Implementation batches (each ≤ ~150 lines, with tests):**
- (a) simplex QP solver
- (b) target precomputation and the option A check (a run, logged as calibration)
- (c) P0, P1, P2
- (d) P3
- (e) the MIQP model
- (f) P4 policy wrapper and benchmark

S-1 goes into (c) if approved.
