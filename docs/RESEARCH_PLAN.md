# Research Plan

**The Value of Machine-Learning Signals under Fixed Transaction Costs, Periodic Contributions and Capital-Gains Taxation**

> This document holds the scientific design.
>
> **Specification frozen as of 15 Oct 2026.** Do not add theoretical scope unless a concrete problem met during the research justifies it; log any such change in `docs/deviations.md`.
>
> **Evidentiary standards are kept separate.** A mathematical result holds under its stated assumptions. An empirical conclusion depends on data quality, estimation uncertainty and the evaluation protocol. Never present one as the other.

---

## 1. Setting and research question

### 1.1 The investor

- **Capital:** very small and growing. It starts at ≈ €50 and grows through monthly contributions $a_t$.
- **Spanish tax resident.**
  - Savings-base progressive rates: the 2025 AEAT schedule is 19 / 21 / 23 / 27 / 30 %; **verify** the rates for each simulated tax year.
  - FIFO for homogeneous securities.
  - **Two-month rule** (Ley IRPF art. 33.5.f): a loss is deferred if homogeneous securities are acquired within two months **before or after** the sale. The AEAT distinguishes several cases: purchases before the sale, holdings remaining after the sale, and partial deferral.
  - Rules for offsetting losses and carrying them forward.
  - Foreign dividend withholding and the international double-taxation deduction.
  - Non-EUR cost bases.
- **Broker:** Trade Republic, the case study for the European neobroker cost structure.
  - Fixed fee per sell and per non-plan buy.
  - **Savings plans:** fractional, executed on fixed dates.
  - Spread embedded in the price; EUR quotes with FX embedded.
- **Open question, critical.** As of 15 Oct 2026, Trade Republic's official Spanish sources conflict:
  - the support article on savings plans says execution is commission-free but mentions a €1 external settlement charge per transaction
  - the plan-setup guide and the public pricing page list savings-plan executions as free, with the €1 applying to individual trades

  Until a contractual or transaction-level source settles it, **run both scenarios: $F_{plan} = 0$ and $F_{plan} = 1$.** The buy/sell asymmetry at the heart of this project depends on it.
- **Distinguish fractional savings-plan purchases from fractional market orders.** The latter are ordinary trades and carry the €1 cost.

### 1.2 Research question

> When, and by how much, does the predictive value of machine-learning return forecasts survive implementation frictions for this investor?

The project has three components, and the **decision problem (2) is the intellectual centerpiece**:
1. Predictive modelling, which supplies the signals.
2. Optimal decisions under fixed costs, scheduled purchases and taxation.
3. Empirical validation, which shows whether the signals are useful.

### 1.3 Headline results

**(a) The economic advantage function over a prespecified capital grid,**

$$\Delta(C) = CE^{A}_\gamma(C) - CE^{P}_\gamma(C),$$

with simultaneous confidence bands. Here $CE$ is the after-tax certainty equivalent, A is the active policy and P is the passive ETF savings plan.

**(b) The break-even region**

$$\mathcal{B} = \{C > 0 : \Delta(C) \ge 0\}, \qquad C_{\min} = \inf \mathcal{B} \ \text{(if } \mathcal{B} \neq \emptyset\text{)},$$

together with the **proportion of bootstrap replicates in which a crossing exists**, reported with the resampling procedure clearly identified. This is a summary of sampling uncertainty under the bootstrap's assumptions, **not** a posterior probability that a threshold exists in the real world. **Do not assume** that $\mathcal B$ is non-empty, an interval, or that its boundary is unique.

**(c) The value of information as a function of capital,**

$$VOI(C) = V(C, \mathcal{I}_{ML}) - V(C, \mathcal{I}_{base}), \qquad \mathcal{I}_{base} \subseteq \mathcal{I}_{ML}.$$

**Proposition (to be proved).** Suppose:
- $\mathcal I_{base} \subseteq \mathcal I_{ML}$
- information is free, i.e., acquiring or processing ML information adds no cost
- the feasible actions, costs, objective and market dynamics are identical under both information structures, so every admissible baseline policy remains admissible under $\mathcal I_{ML}$

Then the optimized expected utility cannot decrease: $VOI(C) \ge 0$. The proof is by inclusion of policy sets. If information is costly (data, compute, extra trades), the conclusion can fail; discuss this.

**Empirical counterpart:** the *realized* incremental value of a trained, restricted, estimated policy can be negative. The gap between the two is a central finding of the project.

### 1.4 Hypotheses (pre-registered in Step 0.6)

- **H1:** A prespecified set of characteristics provides statistically detectable out-of-sample predictive information for next-month cross-sectional EUR returns, after the prespecified multiple-testing correction.
- **H2:** Nonlinear models improve prespecified predictive losses over regularized linear benchmarks. Economic gains are assessed separately, in layers B and C (§9.1).
- **H3:** Deep sequence models' expected QLIKE loss for monthly volatility differs from GARCH/HAR-RV. If equivalence is claimed, it must be backed by a prespecified equivalence margin and an equivalence test.
- **H4:** Characterize the set of capital levels at which each active policy improves after-tax expected utility relative to the passive benchmark. Existence, uniqueness and monotonicity are investigated, not assumed.
- **H5:** Friction-aware policies increase after-tax expected utility relative to naive rebalancing, **out of sample**, across prespecified capital levels.

  Note: under the exact model, an optimizer over a policy class that contains the naive policy cannot do worse. The interesting question is therefore performance under estimation error and real frictions.

### 1.5 Scope: core vs. advanced

The core must answer the research question end to end before any advanced component starts. The conditional autoencoder is never a dependency of the core.

| Core | Advanced |
|---|---|
| Point-in-time data in EUR | Conditional autoencoder (+ SDF interpretation) |
| Factor research | NN1–NN5 ensembles |
| Linear models + LightGBM | LSTM/TCN volatility models |
| EWMA/GARCH/HAR volatility, Ledoit–Wolf | Full approximate dynamic programming |
| Event-driven simulator with exact tax lots | Robust / distributionally robust optimization |
| Policies P0–P3 (+ single-period MIQP) | ES backtests, CVaR optimization |
| Δ(C) bands, break-even region | White's Reality Check, Hansen's SPA, PBO |
| Paper draft | Live paper-trading pipeline, dashboard |

---

## 2. STEP 0 — Preliminaries and feasibility

### 0.1 Literature review → `docs/literature_review.md`

Produce an annotated bibliography covering what each paper does, its key equations, what we reuse, and how our setting differs. It ends with a **gap statement**. If the gap is not real, stop and reframe.

**Asset pricing**
- Fama & French (1993, 2015); Carhart (1997); Jegadeesh & Titman (1993); Novy-Marx (2013); Ang, Hodrick, Xing & Zhang (2006).
- Fama & MacBeth (1973); Newey & West (1987); Harvey, Liu & Zhu (2016).
- Bernard & Thomas (1989).
- Cochrane, *Asset Pricing*: stochastic discount factors and $\mathbb E_t[m_{t+1}R^e_{i,t+1}] = 0$.

**ML and asset pricing**
- Gu, Kelly & Xiu (2020, RFS; 2021, J. Econometrics).
- Kelly, Pruitt & Su (2019), IPCA.
- López de Prado (2018).
- Bailey & López de Prado: probabilistic and deflated Sharpe ratios; probability of backtest overfitting (PBO).
- Grinold & Kahn; **Clarke, de Silva & Thorley (2002)**, the generalized fundamental law with the transfer coefficient.

**Forecast evaluation and inference**
- Diebold & Mariano (1995); **Clark & West (2007)** for nested models.
- White (2000), Reality Check; Hansen (2005), SPA; Hansen, Lunde & Nason (2011), MCS.
- Politis & Romano (1994), stationary bootstrap.
- Inference for roots and level sets, and simultaneous confidence bands.

**Risk**
- Bollerslev (1986); Corsi (2009); Patton (2011); Ledoit & Wolf (2004).
- Kupiec (1995); Christoffersen (1998); Acerbi & Székely (2014).

**Portfolio choice with frictions**
- Markowitz (1952); Kelly (1956); Merton; CRRA utility.
- Michaud (1989); robust optimization (Goldfarb & Iyengar, 2003).
- Magill & Constantinides (1976); Davis & Norman (1990).
- **Morton & Pliska (1995); Korn (1998); Liu (2004)**: fixed costs and impulse control.
- Constantinides (1983); Dammon, Spatt & Zhang (2001): taxes.
- Wash-sale literature; dollar-cost averaging and periodic plans; studies of retail and neobroker investors.

### 0.2 Prerequisites

Give a one-paragraph refresher and a reference for each topic:

- **Probability and statistics:** MLE asymptotics; likelihood-ratio tests; HAC estimators; the dependent-data bootstrap; inference for roots; equivalence testing.
- **Decision theory:** expected utility, CRRA, certainty equivalents.
- **Stochastic dynamic programming:** Bellman optimality; impulse control; quasi-variational inequalities (intuition level).
- **Optimization:** convex QP, KKT conditions, duality, mixed-integer QP, big-M formulations.
- **Asset pricing:** SDF, factor risk premia, no-arbitrage.
- **Latent factor models:** identifiability (rotation, sign and scale indeterminacy).
- **ML:** regularization, gradient boosting, feedforward networks, autoencoders, LSTM/TCN, SHAP.
- **Institutions:** Trade Republic execution and savings plans; Spanish IRPF treatment of gains, losses, FIFO, the two-month rule, carryforwards and dividends.

### 0.3 Frictions register → `config/frictions.yaml`

Each parameter has a value, source and verification date, and **ambiguous items are encoded as scenarios**:
- the per-order fee
- **the plan execution cost (0 / €1)**
- plan eligibility and execution dates
- spreads by trading hours
- tax brackets by year
- FIFO and two-month-rule details
- loss offsetting and carryforward
- dividend withholding and the double-taxation credit

I confirm every item.

### 0.4 Tax-model scope → `docs/math/tax_scope.md`

State explicitly what the tax engine models and what it excludes.

**Minimum scope:**
- realized gains and losses via FIFO lots
- the two-month rule, including purchases *before* the sale and partial deferral
- offsetting and carryforward within the savings base
- dividends and withholding
- tax-year boundaries and payment timing
- non-EUR cost bases

**Out of scope unless needed:** corporate actions beyond splits.

**Online vs. offline:** a live optimizer cannot know future repurchases. It therefore keeps a *provisional* tax state, and the policy constrains repurchases within the window.

### 0.5 Data feasibility gate → `docs/data_audit.md`

**Before the full design is committed**, show that a survivorship-bias-aware, point-in-time dataset can actually be built with the sources available:
- historical constituents
- total returns including **delisting returns**
- filing-date-aligned fundamentals (SEC EDGAR)
- ECB FX rates
- Kenneth French factors
- FRED and ECB macro series
- earnings dates

Separate **index membership** from **broker and savings-plan tradability**, since historical eligibility may not be reconstructible. Document every assumption used to fill such gaps. If the gate fails, propose a reduced design: a shorter sample, a narrower universe, or a different market.

### 0.6 Pre-registration → `docs/preregistration.md`

Commit before any out-of-sample evaluation:
- hypotheses H1–H5 and their estimands
- universe, sample and splits, including the **final untouched holdout**
- the walk-forward scheme
- metrics, tests, significance levels and the multiple-testing procedure
- the list of models and policies
- the capital grid and contribution schedules
- the utility parameters γ

Later deviations go in `docs/deviations.md`.

**Exit criterion:** gap statement, confirmed frictions register, tax scope, passed feasibility gate, committed pre-registration.

---

## 3. Phase 1 — Point-in-time data layer

- **Universe:** $\mathcal U_t$ = constituents as of month t, with a liquidity filter and a tradability flag.
- **EUR total returns:** $r^{EUR}_{i,t+1} = (1+r^{LOC}_{i,t+1})\,X_{t+1}/X_t - 1$, where $X_t$ is the EUR value of one unit of local currency. Delisting returns are included.
- **Characteristics** $z_{i,t}$ use only information available at t. Each month they are rank-normalized cross-sectionally to $[-1, 1]$, with documented missing-value handling.
- **Tests:**
  - an automated no-future-date check
  - survivorship-bias quantification against a current-constituents universe
- **Deliverables:** `panel.parquet`, a data dictionary, a bias report.

---

## 4. Phase 2 — Factor research

- **Characteristics:** momentum (12–1), reversal (1m), size, value, profitability, investment, low volatility, beta, earnings surprise and revisions.
- **IC:** $IC_t = \mathrm{corr}_{S}(z_{\cdot,t}, r_{\cdot,t+1})$; mean IC with HAC standard errors; decay over $h = 1..12$.
- **Fama–MacBeth:** $\hat\gamma = \frac1T\sum_t \hat\gamma_t$ with Newey–West standard errors. Derive why the time series of $\hat\gamma_t$ gives valid inference, and state the conditions.
- **Decile portfolios:** long–short spreads, a monotonicity test, Fama–French-adjusted alpha.
- **Multiple testing:** a prespecified procedure (e.g., Holm or Benjamini–Yekutieli). $|t| > 3$ (Harvey–Liu–Zhu) is reported as a conservative heuristic, not a universal threshold.

---

## 5. Phase 3 — Return forecasting

**Estimand:** $\mu_{i,t} = \mathbb E[r_{i,t+1} \mid \mathcal F_t]$, where $\mathcal F_t$ contains $z_{i,t}$ and macro variables $x_t$.

### Core models

1. Zero and historical-mean benchmarks.
2. OLS-3, Ridge and Elastic Net. Derive the ridge closed form and the bias–variance trade-off.
3. LightGBM.

### Advanced models

**4. NN1–NN5** following Gu–Kelly–Xiu: ReLU, batch normalization, Adam, L1 penalty, early stopping, an ensemble over at least 5 seeds.

**5. Conditional autoencoder.** Reconstruction and forecasting must be kept separate.

- **Model:** $r_{t+1} = \beta(Z_t) f_{t+1} + \varepsilon_{t+1}$, with $\beta(Z_t) = g_\theta(Z_t) \in \mathbb R^{N_t\times K}$.
- **Factor network input:** managed-portfolio returns $x^{mp}_{t+1}$, computed as the least-squares solution of $Z_t x \approx r_{t+1}$ via QR/SVD or ridge, **never** an explicit $(Z_t^\top Z_t)^{-1}$. These contain **realized future returns**, which is legitimate for estimation and reconstruction only.
- **Reconstruction:** $\hat r_{t+1} = \hat\beta(Z_t)\hat f_{t+1}$, evaluated by total $R^2$.
- **Forecast used for trading:** $\hat\mu_{t+1|t} = \hat\beta(Z_t)\,\hat\lambda_t$, where $\hat\lambda_t \approx \mathbb E[f_{t+1}\mid\mathcal F_t]$. Compare the historical factor-mean estimator with a regularized predictor on macro states. Evaluated by predictive $R^2$.
- **Identification:** $\beta f = (\beta A)(A^{-1} f)$ for any invertible $A$. Impose identifying normalizations, or validate only invariant quantities: the factor space (e.g., principal angles between subspaces) and reconstructed or predicted returns.
- **Theory:**
  - Derive how the model nests PCA and IPCA when $g_\theta$ is linear.
  - Relate it to the SDF condition $\mathbb E_t[m_{t+1}R^e_{i,t+1}] = 0$.
  - State which no-arbitrage restrictions the implemented model actually imposes.

### Validation

- **Walk-forward:** expanding window, annual refits, a validation block for early stopping.
- **Embargo:** derived from the label horizon and feature windows. One-month non-overlapping labels may need little or none; justify the choice.

### Metrics and tests

- **Out-of-sample $R^2$:** $R^2_{oos} = 1 - \sum(r-\hat r)^2/\sum r^2$, without demeaning; justify the choice.
- **Diebold–Mariano** on monthly cross-sectional average loss differentials, with HAC standard errors.
- **Clark–West** for nested comparisons, e.g., OLS-3 against larger linear models.
- **Model Confidence Set** across all models.
- Time-block resampling as a robustness check.
- **Prediction stability:** month-to-month rank correlation of forecasts. This feeds the transfer coefficient in §9.2.
- **Interpretability:** SHAP or importance by characteristic group.

---

## 6. Phase 4 — Risk models

### Volatility

- **Core:** EWMA; **GARCH(1,1)**, $\sigma_t^2 = \omega + \alpha\varepsilon_{t-1}^2 + \beta\sigma_{t-1}^2$.
  - Derive the Gaussian and Student-t log-likelihoods.
  - Derive the stationarity condition $\alpha+\beta<1$ and the unconditional variance $\omega/(1-\alpha-\beta)$.
  - Aggregate multi-step forecasts to a monthly horizon.
  - Validate parameter recovery on simulated paths.
- **Core:** HAR-RV.
- **Advanced:** LSTM/TCN.
- **Event adjustment:** an *estimated* variance uplift for months containing an earnings release.
- **Evaluation:** QLIKE and MSE (Patton's robustness argument), Diebold–Mariano, MCS.

### Covariance

- Ledoit–Wolf: derive the optimal shrinkage intensity.
- Report conditioning: eigenvalue spectrum and condition number.

### Tail risk

- VaR and ES at 95 / 99 %.
- **Kupiec POF:** $LR = -2\ln\frac{(1-p)^{T-x}p^x}{(1-\hat\pi)^{T-x}\hat\pi^x} \sim \chi^2_1$.
- **Christoffersen** independence and conditional coverage tests ($\chi^2_1$, $\chi^2_2$). Derive both.
- **Advanced:** Acerbi–Székely ES backtest; CVaR as an alternative risk measure.

---

## 7. Phase 5 — The decision problem (centerpiece)

### 7.1 Event chronology (explicit, month t)

The simulator distinguishes three timestamps for every order: the **decision timestamp**, the **cash-availability timestamp** and the **execution timestamp**. A monthly decision does not mean execution at the decision price.

1. **Decision timestamp.** Observe prices and signals; $\mathcal F_t$ is fixed. The contribution $a_t$, its amount and its arrival date are known at this point (modeling assumption: contributions are deterministic and pre-announced), so they belong to $\mathcal F_t$.
2. The policy chooses its orders. Feasibility check: cash available at each execution date, after fees, must be enough for the orders executing then.
3. **Cash-availability timestamp.** The contribution $a_t$ arrives.
4. **Execution timestamps:**
   - plan buys execute on plan dates at the prices prevailing **on those dates**, after any market moves since the decision, with fee $F_{plan} \in \{0, 1\}$
   - regular buys and sells execute at their own execution timestamps with fee $F$ and spread $s$
5. FIFO lots and the deferred-loss ledger are updated, and realized gains are recorded.
6. Returns, dividends and withholding are realized up to $t+1$.
7. At the tax-year boundary, tax is computed and paid according to the documented convention.
8. At the horizon T, terminal liquidation follows a stated convention: report both after-tax liquidated wealth and pre-liquidation wealth.

### 7.2 State, actions, utility

**State:**

$$S_t = (h_t, c_t, L_t, D_t, G_t, q_t, \tau_t)$$

| Symbol | Meaning |
|---|---|
| $h_t$ | holdings |
| $c_t$ | cash |
| $L_t$ | tax lots |
| $D_t$ | deferred-loss records |
| $G_t$ | year-to-date taxable gains, losses and carryforwards |
| $q_t$ | predictive market state (signals, risk estimates) |
| $\tau_t$ | calendar: plan dates, tax-year position, two-month windows |

**Admissible actions** $\mathcal A(S_t)$:
- long-only, no leverage
- fractional plan buys only on plan dates and only for eligible assets
- regular orders in any quantity (subject to tradability)
- an optional cardinality limit and minimum position size

**Utility:** CRRA, $U_\gamma(W) = W^{1-\gamma}/(1-\gamma)$ (or $\log W$ when $\gamma = 1$), with certainty equivalent $CE_\gamma = U_\gamma^{-1}(\mathbb E[U_\gamma(W_T)])$.
- **Risk profiles** = three prespecified values of γ (conservative, balanced, aggressive).
- **Admissibility.** CRRA utility requires $W > 0$, and long-only does **not** guarantee it: securities can become worthless, and fees and taxes can consume cash. Define

  $$\mathcal A_{adm}(S_t) = \{a \in \mathcal A(S_t) : W_T > 0 \text{ a.s. under the model}\}$$

  as a first approximation. **To be formalized in Phase 5 at the policy level:** whether an action at t is admissible depends on the continuation policy. A policy π is admissible if every state transition it induces is feasible (cash after fees and intermediate tax payments) and wealth is positive wherever utility is evaluated. Prove that the model's assumptions make the admissible set non-empty. Candidate conditions: positive contributions, cash feasibility after costs, no negative cash balances, taxes payable from the portfolio. The simulator enforces cash feasibility at every execution date and asserts $W > 0$ wherever utility is evaluated. Any violation is reported, never silently clipped.
- **Fractional Kelly** is kept as a *benchmark*, via the second-order expansion $\mathbb E\log(1+w^\top R) \approx w^\top\mu - \tfrac12 w^\top\Sigma w$. Label it an **approximation** and state when it breaks down: large losses, concentrated portfolios, fat tails.

### 7.3 Bellman formulation

$$V_T(S_T) = U_\gamma\!\left(W_T^{\text{after-tax}}\right), \qquad V_t(S_t) = \sup_{a\in\mathcal A(S_t)} \mathbb E_t\!\left[V_{t+1}\big(\Phi(S_t, a, R_{t+1}, a_t)\big)\right].$$

Here $\Phi$ is the transition, implemented exactly by the event-driven simulator. Define

$$Q_t(S,a) = \mathbb E_t[V_{t+1}(\Phi(S,a,\cdot))], \qquad \mathcal N_t = \{S : Q_t(S, 0) \ge Q_t(S, a)\ \ \forall a \in \mathcal A(S)\},$$

the **no-trade region**, where 0 means "only scheduled plan buys / no discretionary orders".

- Characterize $\mathcal N_t$ under stated conditions, citing the fixed-cost impulse-control results.
- **Do not assume** it is a symmetric band around the target weights.
- **Advanced:** approximate dynamic programming, e.g., parametric value functions or simulation-based policy search over a class of band and threshold policies.

### 7.4 Single-period MIQP (approximation and benchmark, not the exact solution)

**Binary indicators:** $\delta_i^{sell}$, $\delta_i^{buy,reg}$, $\delta_i^{buy,plan}$, linked to trade sizes with big-M constraints.

**Objective (dimensionally consistent: everything per month, as a fraction of a stated capital base):**

$$\max\ \hat\mu^\top w - \tfrac{\lambda}{2} w^\top\hat\Sigma w - \frac{1}{C_t}\Big(F\!\sum_i(\delta_i^{sell}+\delta_i^{buy,reg}) + F_{plan}\!\sum_i\delta_i^{buy,plan}\Big) - s\,\|w-w_{t^-}\|_1 - \frac{\mathrm{Tax}^{\text{imm}}}{C_t}$$

where $\mathrm{Tax}^{\text{imm}}$ is the **immediate** tax liability of the executed sells. It is computed with auxiliary lot-matching variables (FIFO) and is **not** a function of the weights alone. Future tax consequences belong to the dynamic problem.

**Constraints:**
- budget
- long-only
- cardinality $K$ and minimum position $P_{\min}$
- plan eligibility and dates

The capital-dependent number of positions $K(C)$ is an **output** of the optimization; compare it with the heuristic $\mathrm{clamp}(\lfloor C/P_{\min}\rfloor, 1, K_{\max})$.

### 7.5 Contribution allocation

With $d = w^*(C_t + a_t) - h_t$, solve

$$\min_{b\ge0,\ \mathbf 1^\top b = a_t} \tfrac12 (b-d)^\top \Sigma (b-d).$$

- **KKT conditions:** $\Sigma(b-d) + \nu\mathbf1 - \eta = 0$, with $\eta \ge 0$, $b \ge 0$ and $\eta_i b_i = 0$.
- **Proposition (special case $\Sigma = I$):** $b_i = \max(0, d_i - \nu)$, with ν fixed by the budget. This is water-filling; prove it.
- **General Σ:** the coordinates are coupled and no closed form exists in general; implement and test it as a convex QP.

### 7.6 Estimation error and robustness

- **Error amplification:** $\hat w - w^* = \lambda^{-1}\Sigma^{-1}\varepsilon$, so errors in $\hat\mu$ are amplified along small-eigenvalue directions. Quantify the sensitivity of the weights to errors in $\hat\mu$ and $\hat\Sigma$, and their effect on turnover.
- **Shrinkage** of $\hat\mu$, plus covariance regularization.
- **Advanced, robust mean–variance:** with $\mathcal U_\mu = \{\hat\mu + Au : \|u\|_2\le\rho\}$, the inner minimization gives

  $$\max_w\ \hat\mu^\top w - \rho\|A^\top w\|_2 - \tfrac\lambda2 w^\top\Sigma w$$

  (before costs). Derive it, and link $A$ to the forecast uncertainty estimated in Phase 3.

### 7.7 Policies

| Policy | Description |
|---|---|
| **P0** | ETF savings plan (UCITS world or S&P 500), never sell |
| **P1** | Naive monthly rebalancing to model weights |
| **P2** | Contribution-only rebalancing (§7.5), never sell |
| **P3** | Threshold / no-trade-band policy (parameters chosen in-sample) |
| **P4** | Single-period friction- and tax-aware MIQP (§7.4) |
| **P5** (advanced) | ADP policy |

Every policy is run for each fee scenario × each risk profile × each return model.

---

## 8. Phase 5b — Event-driven simulator and tax engine

- Exact implementation of the chronology in §7.1.
- Tracks every order, fee, spread, FX conversion, dividend, withholding amount, lot, deferred loss and carryforward.
- Tax liabilities are computed from realized transactions and the tax state, never from weights.
- **Tests:**
  - hand-computed Spanish cases: a gain, a loss, partial sales, the two-month rule with purchases before and after the sale, carryforward, a year boundary
  - property tests on correct invariants: e.g., cash conservation; tax liability consistent with the modelled income, offsets and rules (not merely "no tax without gains")

---

## 9. Phase 6 — Evaluation

### 9.1 Three layers (where is predictive value lost?)

- **Layer A — Predictive quality:** IC, $R^2_{oos}$, DM / Clark–West / MCS.
- **Layer B — Frictionless economic value:** long–short and long-only portfolios without costs; Fama–French alpha.
- **Layer C — Implementable retail value:** policies P0–P5 with all frictions, after tax, in EUR.

### 9.2 Generalized fundamental law

$$IR \approx TC \cdot IC \cdot \sqrt{BR}, \qquad \alpha \approx TC\cdot IC\cdot\sqrt{BR}\cdot TE$$

(Clarke, de Silva & Thorley, 2002). This is an **approximation**, not an identity.

The transfer coefficient is **not** simply the Pearson correlation of ideal and implemented weights. In its standard form, it measures alignment between the forecast signal and the implemented **active risk exposures**, under the risk model's geometry; for example, it is formulated in terms of $\Sigma$-scaled quantities such as $\Sigma^{1/2}\Delta w$ against $\Sigma^{-1/2}\alpha$.
- Derive the appropriate risk-adjusted TC for this portfolio-construction framework, including its normalization, and state the assumptions.
- Show with an example that two portfolios can have highly correlated weights but different active risk exposures.
- Estimate TC per policy and capital level.

The key question is whether frictions destroy TC, so that a model with higher IC can deliver less value than a simpler, more stable one.

### 9.3 Break-even analysis

**Simplified analytics (labelled approximation):** with $\Delta(C) \approx \alpha - nF/C - d$,
- $C^* = nF/(\alpha - d)$ exists only if $\alpha > d$
- there is no finite threshold if $\alpha \le d$
- if $n = n(C)$ and the taxes are path-dependent, $\Delta$ can have zero, one or several roots

**Simulation:**
- Monte Carlo over capital paths starting at €50, under the prespecified contribution schedules.
- Stationary block bootstrap of historical returns and signals.
- **Paired comparisons (common random numbers).** Every policy, including P0, is evaluated on the **same** simulated market paths, signals and contribution schedules. The estimand is the difference of **certainty equivalents**, not of expected wealth:

  $$\widehat\Delta(C) = U_\gamma^{-1}\!\Big(\tfrac1M\textstyle\sum_m U_\gamma(W_{T,m}^A)\Big) - U_\gamma^{-1}\!\Big(\tfrac1M\textstyle\sum_m U_\gamma(W_{T,m}^P)\Big),$$

  with both CEs computed on the identical paths $m = 1..M$. Averaging $W_T^A - W_T^P$ instead would estimate the difference in expected terminal wealth, which differs from Δ when γ > 0. Bootstrap resampling must **preserve the pairing**: resample paths or blocks jointly for both strategies. Report the variance reduction achieved compared with independent evaluation.
- For each grid point C: an estimate of $\Delta(C)$ with **simultaneous confidence bands**.
- The break-even region is inferred from the bands.
- Report the **proportion of bootstrap replicates with a crossing**, with the procedure identified and its interpretation limits stated (see §1.3). Handle replicates with zero or multiple crossings explicitly; never report a naive confidence interval for a root.

### 9.4 Performance reporting

- **Wealth decomposition:** $W_T = C_0 + \sum_t a_t + \text{net investment profit}$.
- Report **time-weighted and money-weighted** returns separately; contributions are never counted as profit.
- Utility comparisons use matched cash flows.
- **Also report:**
  - Sharpe and IR against P0
  - maximum drawdown, turnover, fees and taxes paid
  - stress periods: 2008, 2020, 2022
- **Overfitting diagnostics:**
  - probabilistic and deflated Sharpe ratios, using the experiment-log count
  - advanced: White's Reality Check, Hansen's SPA, PBO with a block design, applied only where their assumptions fit the question
- **Final step:** a single evaluation on the untouched holdout. The policy-selection procedure is fixed and documented **before** the holdout is touched: which model, policy, hyperparameters and risk profile get reported, and by what rule. Choosing the "best" policy after seeing holdout results would invalidate the test.

### 9.5 Robustness

- Universes: US and Europe.
- Fee scenarios: €0 / €1 / €2 per order; plan cost 0 / €1.
- The tax engine on and off, with the two-month rule isolated.
- Spread assumptions and contribution schedules.

---

## 10. Phase 7 — Live paper trading (advanced)

- A monthly GitHub Action runs the frozen pre-registered pipeline.
- It records recommended portfolios for each risk profile and capital level (€50, €500, €5,000, €50,000) in an append-only, timestamped git log.
- There is no retraining outside the pre-registered schedule.

---

## 11. Phase 8 — Outputs

1. **Paper (LaTeX):**
   - each important statement labelled as theorem, proposition, approximation, assumption or hypothesis
   - proofs and counterexamples in the appendices
   - target: an SSRN preprint (and arXiv q-fin if endorsed)
2. **Model validation document in the style of SR 11-7:**
   - purpose and design
   - assumptions and limitations
   - data
   - performance testing and sensitivity analysis
   - monitoring and risk rating
3. **Two-page executive summary.**
4. **README** with the headline results first.
5. **Streamlit dashboard** (advanced): choose capital, contribution, γ and fee scenario → see $\Delta(C)$ and the recommended policy.

---

## 12. Milestones

### Core: ≈ 16–20 weeks part-time

| Weeks | Milestone |
|---|---|
| 1–3 | Step 0: literature + gap, frictions verification, tax scope, **feasibility gate**, pre-registration |
| 4–5 | Phase 1 data layer |
| 6–7 | Phase 2 factors; ridge + LightGBM baseline |
| 8–10 | Event-driven simulator + tax engine (heavily tested) |
| 11–12 | Core risk models; policies P0–P3 |
| 13–14 | **End-to-end baseline:** Layers A/B/C, $\Delta(C)$ bands for ridge/LightGBM |
| 15–16 | P4 MIQP, robustness, paper draft |

### Advanced (after the core is complete)

- conditional autoencoder + SDF analysis
- NN ensembles, LSTM/TCN volatility models
- ADP policy, robust optimization
- Reality Check / SPA / PBO
- live pipeline, dashboard, validation document
