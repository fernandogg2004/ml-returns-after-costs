# Deep return forecasting: NN1–NN5 and a conditional autoencoder

> Status: **approved 2026-12-15** (decisions 1-5 as in §7). RESEARCH_PLAN.md §1.5 and §5 (advanced models 4 and 5). **Completed 2026-12-16:** results in `docs/results/deep_forecasting.md`. §0 is kept as written before any model was run.
>
> **Evidence status: exploratory, with rules fixed in advance.** The pre-registration places these models outside the confirmatory set. 𝒪 (2000-01 … 2023-08) has already been searched with 21 signals, and 𝓗 is spent. Fixing the rules now limits our own choices; it does not make 𝒪 new data.

## 0. Questions

- **Q1.** Do a feedforward-network ensemble (NN) or a conditional autoencoder (CA) give forecasts of relative industry returns with a positive mean rank IC on 𝒪?
- **Q2.** Do they have a lower squared forecast error than ridge (M3)?

**What the data can detect, computed from Phase 3 before any deep model is run (approximation: normal limit, and the deep models' standard errors assumed similar to LightGBM's).**

- *Q1.* Standard error of the mean IC ≈ 0.0142. With Holm over two models, 80% power needs a true mean IC of about **0.040** (first Holm step). Ridge's estimate was 0.025 and LightGBM's 0.020.
- *Q2.* The LightGBM–ridge comparison had a standard error of about 0.19 percentage points of $R^2_{oos}$, so 80% power needs a gain of about **0.53 points per month**. For comparison, Gu, Kelly & Xiu (2020) report 0.40% for their best network, on individual stocks and against a zero forecast.
- *New data.* The monthly IC has a long-run standard deviation of about 0.24. The live record would need about **890 months (74 years)** to detect a mean IC of 0.02 with 80% power in one 5% one-sided test, and about 12 years for 0.05.

**So the likeliest outcome is inconclusive, even if a small improvement exists.** Approving this item should rest on that understanding.

## 1. Notation, target and timing

As in `return_forecasting.md`: $\tilde r_{i,t+1}$ is the cross-sectionally demeaned next-month return (decimal, per month); $\mathcal F_t$ is the information at the close of month $t$; $N_t\le49$. Write $M_t=I-\frac1{N_t}\mathbf 1\mathbf 1^\top$, so $\tilde r_{t+1}=M_tr_{t+1}$.

- $Z_t\in\mathbb R^{N_t\times 8}$: the 8 rank scores, in $[-1,1]$, missing values set to 0 as for ridge.
- $d_t\in\{0,1\}^{N_t\times5}$: the 5 missing indicators.
- $x_t\in\mathbb R^3$: `term`, `def`, `mvol`, standardized with **training-block** mean and standard deviation only.

**Lemma 1 (demeaning a forecast).** If $\mathbf 1^\top\tilde r=0$, then for any forecast $\hat\mu$ with cross-sectional mean $m$,
$\lVert\tilde r-\hat\mu\rVert^2=\lVert\tilde r-(\hat\mu-m\mathbf 1)\rVert^2+N m^2$.
*Proof.* Expand with $\tilde r-\hat\mu=(\tilde r-M\hat\mu)-m\mathbf 1$; the cross term is $-2m\,\mathbf 1^\top(\tilde r-M\hat\mu)=0$. ∎

Demeaning therefore never increases the loss, and it changes neither the rank IC nor the fully invested target $w^*$. The networks have a demeaned output by construction. **For a like-for-like Q2, the ridge forecasts are demeaned in the same way.** The registered H2 results stay as reported.

## 2. NN1–NN5

**Model.** $\hat\mu_t=s\,M_t\,h_\theta(Z_t,d_t,x_t)$, where $h_\theta$ is applied to each industry (16 inputs) and $s$ is the training-block standard deviation of $\tilde r$. Hidden layers follow Gu, Kelly & Xiu (2020, §1.7): (32), (32,16), (32,16,8), (32,16,8,4), (32,16,8,4,2); ReLU; batch normalization before each activation; linear output. Trainable parameters, without batch normalization: 577, 1,089, 1,217, 1,249, 1,257.

**Estimator.** For months $t$ in the training block,
$$\min_\theta\ \frac1{|\mathcal T|}\sum_{t\in\mathcal T}\frac1{N_t}\Big\lVert\tfrac1s\tilde r_{t+1}-M_th_\theta(Z_t,d_t,x_t)\Big\rVert^2+\kappa\lVert\theta_W\rVert_1 ,$$
with $\theta_W$ the weights (not biases or batch-normalization parameters). The scaled loss and $h_\theta$ are dimensionless, so $\kappa$ is too.

**Training.** Adam (Kingma & Ba 2015); one batch is 12 randomly drawn whole months, because $M_t$ needs complete months; at most 100 epochs; early stopping on validation loss with patience 5; the best epoch is kept. The problem is nonconvex: **no global optimality or uniqueness of $\theta$ is claimed**, and seeds give different fits. The forecast averages 5 seeds.

**Grid (ours).** $\kappa\in\{10^{-5},10^{-4},10^{-3}\}$, learning rate $\in\{10^{-3},10^{-2}\}$. Gu, Kelly & Xiu give their values in an internet appendix that I could not read, so these are **not** claimed to be theirs.

**Primary model NN\*.** For each test year, depth, $\kappa$ and learning rate are chosen together by the validation loss of the 5-seed average: 30 configurations. NN1–NN5 are also reported separately, as descriptive results.

## 3. Conditional autoencoder

### 3.1 Model

$$\tilde r_{t+1}=M_t\,\beta_\theta(Z_t,d_t)\,f_{t+1}+\varepsilon_{t+1},\qquad f_{t+1}=W\,x^{mp}_{t+1},\qquad \beta_\theta\in\mathbb R^{N_t\times K},\ W\in\mathbb R^{K\times8}.$$

- **Managed portfolios** $x^{mp}_{t+1}=\arg\min_x\lVert M_tZ_tx-\tilde r_{t+1}\rVert$, the minimum-norm least-squares solution from the SVD; no inverse is formed.
- **Loading network:** CA0 linear; CA1 (32); CA2 (32,16); CA3 (32,16,8), with the same L1 penalty, batch normalization and seeds as §2. The factor side is linear. These shapes come from a secondary summary of Gu, Kelly & Xiu (2021), not from the article itself.
- **Why demeaning is harmless:** if $r=\beta f+\varepsilon$, then $M r=(M\beta)f+M\varepsilon$. The factor structure is kept. A factor on which every industry loads equally disappears, so the model says nothing about the market level.

### 3.2 Reconstruction is not forecasting

$x^{mp}_{t+1}$ contains returns of month $t+1$. Hence:

| Quantity | Formula | Use |
|---|---|---|
| Reconstruction | $\hat r_{t+1}=M_t\hat\beta_t\hat f_{t+1}$ | estimation and total $R^2$ only |
| **Forecast** | $\hat\mu_t=M_t\hat\beta_t\hat\lambda$ | every test in §5 |

$\hat\lambda$ is the mean of $\hat f_s=\hat Wx^{mp}_s$ over the training and validation labels, all dated by December of year $y-1$ (as for M1), held fixed through test year $y$. This gives CA the same information date as the other models. A variant in which $\hat\lambda_t$ is a ridge prediction from $x_t$ is descriptive.

**Estimation.** Minimize the reconstruction loss plus the L1 penalty, with early stopping on validation reconstruction loss. Choose architecture, $K\in\{1,3,5\}$ and $\kappa$ by the validation loss of the **forecast**, with $\hat\lambda$ then computed from training labels only. The learning rate is $10^{-3}$. That makes 36 configurations, 5 seeds each. **Primary model CA\*** is the selected one.

### 3.3 Identification

For any invertible $A$, $(\beta A)(A^{-1}f)=\beta f$ and $(\beta A)(A^{-1}\lambda)=\beta\lambda$. So $\beta$, $f$ and $\lambda$ are not identified separately. The reconstruction, the forecast and the factor space are invariant. **Seeds are averaged on $\hat\mu$ only**, and simulations test only invariant quantities.

### 3.4 What the model nests

**Proposition 2 (CA0 and IPCA).** Let $S_t=Z_t^\top M_tZ_t$ have full rank, take $\beta_t=Z_t\Gamma$ with $\Gamma$ of full column rank $K$, and drop penalties and $d_t$. IPCA (Kelly, Pruitt & Su 2019) minimizes $\sum_t\lVert\tilde r_{t+1}-M_tZ_t\Gamma f_{t+1}\rVert^2$ over $\Gamma$ and free $f_{t+1}$. Then:

1. IPCA's optimal factors, given $\Gamma$, satisfy $(\Gamma^\top S_t\Gamma)f_{t+1}=\Gamma^\top S_t\,x^{mp}_{t+1}$.
2. CA0 is IPCA with the restriction that $f_{t+1}=Wx^{mp}_{t+1}$ for a **constant** $W$, so its minimized in-sample loss is at least IPCA's.
3. If $S_t=c_tS$ with $c_t>0$, the two minimized losses are equal.

*Proof.* (1) is the normal equation, using $Z_t^\top\tilde r_{t+1}=Z_t^\top M_t\tilde r_{t+1}=S_tx^{mp}_{t+1}$. (2) CA0 minimizes the same objective over a subset of the factor paths. (3) $c_t$ cancels in (1), so the optimal map $(\Gamma^\top S\Gamma)^{-1}\Gamma^\top S$ is constant and feasible for CA0. ∎ (The inverse is notation; the code solves a linear system.)

Our rank scores make the diagonal of $S_t$ nearly constant but not its off-diagonal entries, so here CA0 is only an **approximation** to IPCA.

**PCA.** If $Z_t$ is replaced by $I_N$ on a balanced panel, then $\beta=\Gamma$ is constant, the managed portfolios are the returns, and CA0 is a linear autoencoder. Its optimal reconstruction is the projection on the first $K$ principal components of the uncentred second-moment matrix (Baldi & Hornik 1989), unique if the $K$-th and $(K+1)$-th eigenvalues differ.

### 3.5 A blind spot of the factor side (added 2026-12-15, found by V6)

**Proposition 4.** Let $\tilde r_{t+1}=M_t\beta_tf_{t+1}+\varepsilon_{t+1}$ and let $M_tZ_t$ have full column rank. Then $x^{mp}_{t+1}=S_t^{-1}Z_t^\top M_t\beta_tf_{t+1}+S_t^{-1}Z_t^\top M_t\varepsilon_{t+1}$. If the $k$-th loading column satisfies $Z_t^\top M_t\beta_{t,k}=0$, then $x^{mp}_{t+1}$ does not depend on $f_{k,t+1}$.
*Proof.* Substitute into the normal equations $S_tx^{mp}_{t+1}=Z_t^\top\tilde r_{t+1}$. ∎

So the model cannot recover a factor whose loadings are uncorrelated in the cross-section with **every** characteristic, such as $z_jz_k$ or $|z_j|$ with symmetric independent scores, however flexible the loading network is. NN1–NN5 have no such restriction. The first version of V6 used two such loadings and showed an angle of 86° at every $T$, equal to the bound for the best linear map. V6 now has an identifiable case, which carries the acceptance rule, and that blind case, reported.

### 3.6 Reading as a stochastic discount factor

**Proposition 3.** Assume $\tilde r_{t+1}=\tilde\beta_tf_{t+1}+\varepsilon_{t+1}$ with $\tilde\beta_t$ known at $t$, finite second moments, $\mathbb E_t[\varepsilon_{t+1}]=0$, $\mathrm{Cov}_t(\varepsilon_{t+1},f_{t+1})=0$, $\lambda_t=\mathbb E_t[f_{t+1}]$ and $\Sigma_{f,t}=\mathrm{Var}_t(f_{t+1})\succ0$. Let $b_t$ solve $\Sigma_{f,t}b_t=\lambda_t$ and $m_{t+1}=1-b_t^\top(f_{t+1}-\lambda_t)$. Then $\mathbb E_t[m_{t+1}]=1$ and $\mathbb E_t[m_{t+1}\tilde r_{t+1}]=0$.
*Proof.* $\mathbb E_t[m\tilde r]=\mathbb E_t[\tilde r]-\mathrm{Cov}_t(\tilde r,f)b_t=\tilde\beta_t\lambda_t-\tilde\beta_t\Sigma_{f,t}b_t=0$. ∎

**What is and is not imposed.**
- Imposed: no intercept, so expected relative returns come only from loadings times factor premia.
- **Not** imposed: $m_{t+1}>0$. A linear $m$ can be negative, so this is linear pricing, not absence of arbitrage.
- It prices relative (zero-cost) returns only, not the market level.
- $\mathbb E_t[\varepsilon_{t+1}]=0$ is an assumption. If mispricing exists outside the $K$ factors, CA misses it by design and NN does not.

## 4. Walk-forward

Same splits as Phase 3 (`walkforward.py`): expanding training from 1970, 1-month purge, 59 validation months, 1-month purge, test year; refit every January for 2000–2023; fitted on training only (D-005). `check_split` applies unchanged.

**Development block.** All engineering and any change to grids or training settings happen on test years **1990–1999**. The code and settings are then frozen by commit, and 𝒪 is run **once**. Any later change is a logged deviation.

**Development revision (2026-12-15, the only one).** The first development run showed (a) the linear autoencoder still improving at the 100-epoch cap in most seeds of 1993–1996, and (b) both models mostly choosing the largest penalty, $\kappa=10^{-3}$. Two settings were changed for these reasons: the epoch cap is **400 for CA** (NN keeps 100), and **$\kappa=10^{-2}$ is added** to both grids, giving 40 NN and 48 CA configurations, **88 per year** in place of 66. It was decided before the rerun that the revision stays whatever the rerun shows. The first run's test results were visible when the change was made; they are kept in the log, and the development block is not evidence.

## 5. Tests and outputs on 𝒪 ($T=284$)

| Test | Estimand | Procedure | Family |
|---|---|---|---|
| **T1** | $\mathbb E[IC_t]$ for NN\* and CA\* | one-sided ($>0$), Newey–West lag 5 and fixed-$b$, as H1-model | Holm over 2 |
| **T2** | $\mathbb E[\bar L^{M3}_t-\bar L^{m}_t]$, $m\in\{$NN\*, CA\*$\}$, demeaned forecasts | one-sided Diebold–Mariano, HAC lag 5, as H2 | Holm over 2 |

- Estimates come with 90% two-sided intervals, and T2 also in $R^2_{oos}$ points.
- **Search adjustment:** the Reality Check and SPA of `data_snooping.md` are rerun on the 21 earlier signals plus NN1–NN5, NN\*, CA\* and the macro-premium CA: 29 candidates. If T1 rejects but SPA does not, the note must say the finding does not survive the search.
- **Descriptive:** NN1–NN5 separately; CA total $R^2$ against predictive $R^2$; $R^2_{oos}$ against M0 and M3; MCS over M0–M5, NN\* and CA\*; halves 2000–2011 and 2012–2023; month-to-month rank stability; spread across seeds; chosen configurations and grid edges.
- **No equivalence claim:** no margin is set.
- All 88 configurations per year (66 before the development revision, §4) are recorded as trials.

## 6. Validation before 𝒪

| # | Check | Acceptance |
|---|---|---|
| V1 | Gradients of both losses against central differences (double precision, batch normalization in evaluation mode) | relative error < 1e-5 |
| V2 | Leakage: change all data after month $t$; `check_split` on every refit | forecasts up to $t$ identical |
| V3 | Lemma 1 and invariance of $\hat\mu$ and $\hat r$ under $(\beta A,A^{-1}f,A^{-1}\lambda)$ | 1e-10 |
| V4 | Proposition 2: IPCA by alternating least squares (our code) against CA0 on simulated data with constant $S_t$; PCA case | losses within 1% |
| V5 | NN\* on simulated panels: planted interaction with a strong signal; linear signal | beats ridge on the first; on the second, not worse than ridge by more than 3 Monte Carlo s.e. |
| V6 | CA on simulated 3-factor data with nonlinear loadings, growing $T$ | identifiable case (Proposition 4): largest principal angle to the true factor space and forecast error both fall as $T$ grows; blind case and the linear-map bound reported |
| V7 | Placebo: returns permuted across industries within each month, development block, 20 repetitions | average IC within 3 s.e. of 0 |
| V8 | Determinism | identical reruns on this machine, CPU, one thread per job |
| V9 | **Realistic-signal simulation:** 𝒪-sized panel with a true IC near 0.02–0.04 | power of T1 and T2 reported next to the results; no pass mark |

**V6 result and correction (2026-12-15, simulated data only).** Identifiable case, 5 repetitions, $T=120,360,1080$: forecast error 0.0051, 0.0031, 0.0024 (a zero forecast gives 0.0122), so that half of the rule passes. The angle is 26.9°, 24.6°, 27.0° and **does not fall, so the rule fails as written**. The rule was wrong: given $Z_t$ and homoskedastic noise, the error of $x^{mp}$ has variance $\sigma^2S_t^{-1}$, which depends on the number of industries, not on $T$. The best linear map from $x^{mp}$ to the true factors has the same angle (26.8°, 24.5°, 27.0°), so the network reaches the bound at every $T$. The rule used from here on is: forecast error falls with $T$, and the angle is within 1° of that bound. Blind case: 84–88°, as Proposition 4 predicts.

**V5 result (2026-12-16, simulated data only): fails as written with the final settings.** Interaction signal: NN\* beats ridge by 0.0056 of $R^2$ (s.e. 0.0008), so that half passes. Linear signal: NN\* trails ridge by 0.0020 (s.e. 0.0005), which is 3.8 s.e. against a limit of 3. Before the development revision it trailed by 2.9 s.e. and passed.

*Diagnosis* (`sim_checks.py v5t`, linear signal, 10 repetitions, written after the failure):

| Training months | noise sd | $R^2$ gain of NN\* over ridge (s.e.) | NN\* slope on the truth | shrinkage loss, NN\* / ridge | noise loss, NN\* / ridge |
|---|---|---|---|---|---|
| 150 | 0.05 | −0.0017 (0.0005) | 0.74 | 0.0012 / 0.0006 | 0.0016 / 0.0005 |
| 300 | 0.05 | −0.0012 (0.0002) | 0.85 | 0.0005 / 0.0003 | 0.0014 / 0.0004 |
| 1,200 | 0.05 | −0.0010 (0.0002) | 0.85 | 0.0005 / 0.0001 | 0.0008 / 0.0001 |
| 300 | 0.0005 | +0.0023 (0.0001) | 0.999 | 0.0000 / 0.0024 | 0.0001 / 0.0000 |

With almost no noise the network recovers the linear signal, so there is no sign of a coding error. With noise its forecasts vary more than ridge's and are shrunk more. The gap falls with training length, but the drop from 150 to 1,200 months is only about 1.5 s.e., and the gap is still 4.5 s.e. at 1,200 months: part of the cost comes from the training procedure, not only from the sample size. The rule asked for no detectable loss against a benchmark that is correctly specified for this signal; any true loss fails it once there are enough repetitions. Consequence for 𝒪: where the truth is linear, T2 is tilted slightly against NN\*. No model setting was changed. **Author's decision (2026-12-16, before 𝒪 was run):** run 𝒪 with the frozen settings and report this failure in the results note. The code and settings are frozen at the commit that adds this sentence.

**V7 result:** passes. Mean placebo IC over 20 repetitions: NN\* −0.0011 (s.e. 0.0037), CA\* −0.0031 (0.0032).

**V9 result (8 repetitions).** The true signal has mean IC 0.050, above the 0.02–0.04 planned, so this overstates power at the planned strength. Mean IC: NN\* 0.009, CA\* 0.009, ridge 0.014. Holm-adjusted 5% rejections: T1 in 0 of 8 for NN\* and 1 of 8 for CA\*; T2 in 0 of 8 for both. Eight repetitions give only a rough estimate of power.

V5 and V6 show that the code can learn. V9 shows whether it can learn at the signal strength this project has.

## 7. Decisions requested

1. **Go ahead given the power in §0?** *Recommended: yes, as a pre-specified exploratory comparison, accepting that it will probably be inconclusive.* Alternative: stop the forecasting track here and go to the policy item (ADP and robust policies).
2. **Primary models:** NN\* and CA\*, each chosen on validation data. *Recommended.* Alternative: NN1–NN5 and CA as six primary models, with Holm over 6 and less power.
3. **Benchmark for T2:** ridge (M3), which isolates the value of nonlinearity with nearly the same inputs. *Recommended.* Alternative: LightGBM (M5), the model the policies use.
4. **Design and grids** of §2–§4, including the 1990–1999 development block and $\hat\lambda$ fixed each January.
5. **Scope:** forecasts only. No policy is rerun and nothing is added to the live record. *Recommended.* If T1 rejects **and** SPA agrees, a policy evaluation on 𝓔 would be proposed separately.

No new dependency or download: PyTorch is already installed (H3).

## 8. Literature

**Checked in the source:**
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies* 33(5), 2223–2273. (Layer sizes, regularization methods, undemeaned $R^2_{oos}$ and cross-sectional Diebold–Mariano test read in the published article.)

**Citation checked, full text not read:**
- Gu, S., Kelly, B. & Xiu, D. (2021). Autoencoder asset pricing models. *Journal of Econometrics* 222(1), 429–450.
- Kelly, B., Pruitt, S. & Su, Y. (2019). Characteristics are covariances: a unified model of risk and return. *Journal of Financial Economics* 134(3), 501–524.

**Citation checked 2026-12-16 (journal, volume and pages or identifier), full text not read:**
- Baldi, P. & Hornik, K. (1989). Neural networks and principal component analysis: learning from examples without local minima. *Neural Networks* 2(1), 53–58.
- Kingma, D. & Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*; arXiv:1412.6980.
- Ioffe, S. & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing internal covariate shift. *ICML*, PMLR 37, 448–456.

**To study more deeply:** why $\beta$ and $f$ are identified only up to rotation; the difference between total and predictive $R^2$; and why a linear SDF does not rule out arbitrage.
