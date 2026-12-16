# Phase 3: Return forecasting, specification

**Status:** approved 2026-11-19 as proposed: train-only refit, grids §5, LightGBM dependency, ALFRED browser check; D-005 logged.
**Implements:** `RESEARCH_PLAN.md` §5 (core models only) and pre-registration §2–3 and §6 (**H1-model**, **H2**), under design R3.
**Data:** `load_panel()` only (holdout-guarded). The features, target and model list are fixed by the pre-registration. Phase 2 results change nothing here (firewall).

---

## 1. Estimand and target

$$\mu_{i,t}=\mathbb E\big[\tilde r_{i,t+1}\mid\mathcal F_t\big],\qquad \tilde r_{i,t+1}=r_{i,t+1}-\tfrac{1}{N_t}\textstyle\sum_{j\in\mathcal U_t} r_{j,t+1}.$$
- The target is the **cross-sectionally demeaned** next-month return. It is in EUR from label month 1999-02, and in USD before that, which is admissible by the pre-registration lemma.
- **Why relative:** all active policies are fully invested (pre-registration §2), so only relative forecasts enter the decision.
- **Consequence:** the model's information set is the cross-section at $t$. Macro variables, which are common to all $i$, can only matter through **interactions** with characteristics.

## 2. Models (core, pre-registered)

| ID | Model | Inputs | Fit |
|---|---|---|---|
| M0 | Zero forecast $\hat\mu=0$ (≡ cross-sectional mean) | — | — |
| M1 | Historical mean: industry $i$'s expanding mean of $\tilde r_{i,s+1}$, $s<t$ | own history | — |
| M2 | OLS-3 | $z_{mom}, z_{bm}, z_{size}$ + intercept | `lstsq` |
| M3 | Ridge | 8 rank scores $z_k$ + 5 missing indicators | SVD closed form (§3) |
| M4 | Elastic net | same as M3 | coordinate descent (standardized inputs) |
| M5 | LightGBM | 8 $z_k$ + `term`, `def`, `mvol` (pre-registration §2: macro inputs for LightGBM only) | gradient boosting with early stopping |

**Pooling.** All models are pooled across industries: one coefficient vector or tree ensemble for the whole panel, as in GKX 2020. Industry fixed effects are excluded, since M1 is the benchmark that captures them.

## 3. Ridge: closed form, computation, bias–variance (derivation)

For a design $X\in\mathbb R^{n\times p}$ (centered, columns on a common scale; the intercept is unpenalized and handled by centering) and response $y$:
$$\hat\beta_\lambda=\arg\min_\beta \|y-X\beta\|^2+\lambda\|\beta\|^2=(X^\top X+\lambda I)^{-1}X^\top y.$$

**Computation (no inverse).** With the thin SVD $X=UDV^\top$, $d_j$ the singular values:
$$\hat\beta_\lambda=V\,\mathrm{diag}\!\Big(\frac{d_j}{d_j^2+\lambda}\Big)U^\top y.$$
This is stable for any $\lambda>0$, including rank-deficient $X$. The SVD is computed once per refit and reused across the whole $\lambda$ grid.

**Proposition 2 (bias–variance).**
- *Assumptions:*
  - $y=X\beta+\varepsilon$
  - $\mathbb E[\varepsilon\mid X]=0$, $\mathrm{Var}(\varepsilon\mid X)=\sigma^2I$
  - $X$ fixed
- *Claims:*
  - $\mathbb E\hat\beta_\lambda-\beta=-\lambda V\mathrm{diag}\big(\frac{1}{d_j^2+\lambda}\big)V^\top\beta$
  - $\mathrm{Var}(\hat\beta_\lambda)=\sigma^2V\mathrm{diag}\big(\frac{d_j^2}{(d_j^2+\lambda)^2}\big)V^\top$
- *So:* shrinkage is strongest along small-singular-value directions, and the MSE trade-off is governed by $\lambda$ relative to $d_j^2$. The proof is two lines of algebra on the SVD form and goes in the derivations note.
- *Caveat:* homoskedastic, independent errors are **not** the panel's error structure (common shocks, D3). The proposition explains the shrinkage mechanism; it is not used for inference. Inference on forecasts uses DM/CW over time (§6).

**Elastic net:** $\min \frac{1}{2n}\|y-X\beta\|^2+\lambda\big(\alpha\|\beta\|_1+\frac{1-\alpha}{2}\|\beta\|^2\big)$, solved by cyclic coordinate descent with soft-thresholding (Friedman, Hastie & Tibshirani 2010). It is implemented in-house: about 40 lines, tested against the ridge closed form at $\alpha=0$ and against the lasso KKT conditions at $\alpha=1$.

## 4. Walk-forward protocol (leakage control)

For each **test year** $y\in\{2000,\dots,2023\}$ (the last one runs through feature month 2023-08, the last before the holdout), refit in January:

| Block | Feature months | Notes |
|---|---|---|
| Training | 1970-01 → (y−5)-11 | expanding |
| *purge* | (y−6)-12 | 1 month |
| Validation | (y−5)-01 → (y−1)-11 | 59 months: tuning and early stopping only |
| *purge* | (y−1)-12 | 1 month |
| Test | y-01 → y-12 | out-of-sample forecasts |

*Amended at implementation (2026-11-19).* The approved table had training ending at (y−5)-11 and validation starting at (y−4)-01. That is 47 validation months, not the stated 59 or the pre-registered 60. The rows above restore the pre-registered 60-month block (59 after the purge).

**What the purge does (corrected derivation).** A row dated $t$ has label month $t+1$. The first test decision is made at the end of y-01, when $r_{y\text{-}01}$ is already known.
- So the validation row (y−1)-12, whose label month is y-01, would **not** leak future information into any test forecast. Test labels are y-02 onwards, so there is no label overlap.
- Likewise, a label reappearing as a later row's `rev` or `mom` input is not leakage, because those rows are dated after it.
- The purge therefore enforces a **stronger, deliberate condition**: every label used for fitting (training or validation) is dated **no later than the month before the block it serves**. The model for year $y$ uses only information available by 31 December $y-1$, i.e., a model fixed at the start of the year. Validation mimics the same timing relative to training.
- My earlier statement that the purge removes a label overlap was wrong. It is a conservative timing rule, not a leakage fix.
- **Mechanical test (per refit):** last training label month < first validation feature month, and last validation label month < first test feature month.

Since labels are one month and non-overlapping, no longer embargo is warranted.

**Relation to the pre-registration (§2).** The pre-registration specifies a 60-month validation block before the test year and a purge of the boundary feature month. The table above does exactly that at the validation|test boundary, leaving 59 effective validation months. It **adds** the analogous one-month purge at the training|validation boundary, so that tuning follows the same timing rule. This is stricter, not looser, and is logged as D-005.

**Refit rule (proposed).** The final model for test year $y$ is the one fitted on **training only**, with hyperparameters and LightGBM's number of trees chosen on validation. There is no refit on train ∪ validation.
- *Rationale:* early-stopping tree counts do not transfer cleanly to a larger sample.
- *Cost:* the last 5 years before each test year are used for tuning, not fitting.
- *Alternative:* refit on train ∪ validation with the selected hyperparameters.

## 5. Hyperparameter grids (pre-specified; each configuration counts as a trial for the deflated Sharpe ratio)

| Model | Grid | Size |
|---|---|---:|
| Ridge | $\lambda\in\{10^{-2},10^{-1.5},\dots,10^{4}\}$ (13 values), on $X^\top X/n$ scale | 13 |
| Elastic net | $\alpha\in\{0.1,0.5,0.9\}$ × 13 values of $\lambda$ (log grid from $\lambda_{max}$ down to $10^{-3}\lambda_{max}$) | 39 |
| LightGBM | num_leaves ∈ {3, 7, 15} × min_data_in_leaf ∈ {200, 1000} × learning_rate ∈ {0.01, 0.05} × feature_fraction ∈ {0.5, 1.0}; lambda_l2 = 1; max 2,000 trees with early stopping (patience 50) on validation MSE | 24 |

**Selection criterion:** the validation **mean of monthly cross-sectional MSE**. This is the same loss as H2, so tuning and testing target the same estimand.

**Determinism:** LightGBM runs with `deterministic=True`, `num_threads=1`, `seed` fixed per refit, and `force_row_wise=True`. Versions and seeds are logged with every run.

## 6. Metrics and hypotheses

Forecasts $\hat\mu_{i,t}$ are collected over all test months, about 284.

- **Out-of-sample $R^2$ (GKX convention):** $R^2_{oos}=1-\frac{\sum_{t,i}(\tilde r_{i,t+1}-\hat\mu_{i,t})^2}{\sum_{t,i}\tilde r_{i,t+1}^2}$.
  - *Justification for not demeaning:* the target is already cross-sectionally demeaned, so the denominator is the loss of M0, which is the natural no-skill benchmark for relative forecasts.
  - $R^2_{oos}$ against M1 is also reported.
- **Monthly loss:** $\bar L^{(m)}_t=\frac1{N_t}\sum_i(\tilde r_{i,t+1}-\hat\mu^{(m)}_{i,t})^2$.

| H | Estimand | Test | Family |
|---|---|---|---|
| **H1-model** | $\mathbb E[IC_t]$ of the M3 and M5 forecasts (Spearman, as in Phase 2) | **one-sided** $H_1: >0$, NW + fixed-$b$ | Holm across 2 |
| **H2** | $\mathbb E[\bar L^{M3}_t-\bar L^{M5}_t]$ and $\mathbb E[\bar L^{M4}_t-\bar L^{M5}_t]$ | **one-sided** DM ($H_1$: LightGBM has lower loss), HAC | Holm across 2 |
| H2-aux | M2 (OLS-3) nested in the M3 feature set | Clark–West, one-sided, reported separately | — |

- *H1-model is one-sided:* a forecast is useful only if its IC is positive, so the direction is fixed by construction, not chosen from the data (unlike the D-004 issue).
- *DM validity:* the loss differential is a function of estimated models. With expanding-window estimation, Giacomini–White's conditional framework is the cleanest justification for DM on non-nested models. This is noted as a limitation, not proved.
- **Secondary (exploratory):**
  - Model Confidence Set (Hansen–Lunde–Nason 2011) across M0–M5
  - DM on 2000–2011 vs. 2012–2023 halves
  - **prediction stability**: mean month-to-month Spearman correlation of $\hat\mu_{\cdot,t}$ with $\hat\mu_{\cdot,t-1}$, which feeds the transfer coefficient in Phase 6
  - **interpretability**: LightGBM TreeSHAP contributions (`pred_contrib=True`, no extra dependency) and ridge coefficients, aggregated by characteristic

## 7. Validation protocol (acceptance tests, before any real-data result)

1. **Ridge:** the SVD closed form equals the augmented least-squares solution $\begin{bmatrix}X\\\sqrt\lambda I\end{bmatrix}\beta\approx\begin{bmatrix}y\\0\end{bmatrix}$ to 1e-10. It tends to OLS as $\lambda\to0$ on full-rank $X$. The Prop. 2 bias formula is checked by Monte Carlo.
2. **Elastic net:** $\alpha=0$ matches ridge, after rescaling $\lambda$ between the two parameterizations. At $\alpha=1$ the solution satisfies the lasso KKT conditions to 1e-8. Recovery of a sparse $\beta$ in simulation.
3. **LightGBM (simulation recovery):** on a simulated panel with a known **nonlinear** signal (e.g., $\mu=0.01\,\mathrm{sign}(z_1)\,z_2$), LightGBM beats ridge in out-of-sample MSE. On a **linear** signal, ridge is not worse than LightGBM by more than MC error. Determinism: two runs with the same seed are bit-identical.
4. **Walk-forward leakage test:** for every refit, label months of training and validation rows < first test label month. No test row is used in fitting. Purge months are absent.
5. **DM / CW size:** in simulation, under equal predictive ability (DM) and under the nested null (CW), the rejection rate is 5% ± MC error at T = 284.
6. **Dimensional check:** forecasts are in decimal return per month. $R^2_{oos}$ and IC are dimensionless.

## 8. Decisions requested

1. **Refit rule:** train-only with validation tuning (proposed), or refit on train ∪ validation. The additional train|validation purge in §4 is logged as D-005.
2. **Hyperparameter grids** in §5: 13 + 39 + 24 = 76 configurations per refit year, all logged as trials.
3. **Dependency:** add **`lightgbm`** to the project (PyPI, Microsoft). This is a download that needs your OK. Elastic net, MCS and DM/CW are implemented in-house, with no further dependencies.
4. **ALFRED check (open since Phase 1).** Before LightGBM uses `term` and `def`, I verify that GS10, TB3MS, BAA and AAA have no historical revisions. Method: compare the earliest available vintage with the current snapshot via ALFRED, which needs either a FRED API key (account creation is your call) or a manual check of the ALFRED vintage pages in the browser (proposed). If revisions exist, vintages are used, or the macro inputs are dropped (that would be a logged deviation).

**Study more deeply** 📚:
- Hastie, Tibshirani & Friedman, *ESL* §3.4 (ridge/lasso via SVD)
- Friedman, Hastie & Tibshirani (2010, *J. Statistical Software*) on coordinate descent
- Giacomini & White (2006, *Econometrica*) on conditional predictive ability
- Clark & West (2007)
