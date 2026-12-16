# Literature review and gap statement (Step 0.1)

**Status:** draft for approval · **Compiled:** 2026-11-19 · Plan reference: `docs/RESEARCH_PLAN.md` §0.1

## How to read this document

- Each entry gives: **what it does**, **key equations**, **what we reuse**, and **how our setting differs**.
- **Verification tags.**
  - **[V]**: the bibliographic record (authors, venue, volume, pages) was checked online on 2026-11-19.
  - **[M]**: the record is from memory and must be checked before it is cited in the paper.
- Most summaries of paywalled papers rest on abstracts and standard knowledge of the paper, not on a full re-read. The equations are textbook forms of each paper's result, written in our notation.
- Labels follow the project rules. Where a paper's result is used, its assumptions are stated, because several **do not match our setting**.
- 📚 marks topics you should study more deeply.

---

## 1. Asset pricing: characteristics and factors

**Fama & French (1993)**, *J. Financial Economics* 33(1), 3–56 [M]. **Fama & French (2015)**, *JFE* 116(1), 1–22 [M].
- **Does:** time-series factor models, with three factors (MKT, SMB, HML) and later five (+ RMW, CMA).
- **Equation:** $R_{i,t}-R_{f,t} = a_i + b_i\,MKT_t + s_i\,SMB_t + h_i\,HML_t\ (+ r_i RMW_t + c_i CMA_t) + e_{i,t}$.
- **Reuse:**
  - the Layer-B alpha (§9.1)
  - size, value, profitability and investment characteristics
  - factor returns from Kenneth French's library (free, which matters for the feasibility gate)
- **Differs:** factors are USD long–short portfolios. Our investor is long-only and EUR-based, so the FX translation of factor returns has to be explicit.

**Carhart (1997)**, *J. Finance* 52(1), 57–82 [M]. **Jegadeesh & Titman (1993)**, *JF* 48(1), 65–91 [M].
- **Does:** momentum. JT form portfolios on past J-month returns and hold them K months. Carhart adds UMD as a fourth factor.
- **Reuse:** the 12–1 momentum characteristic $z^{mom}_{i,t} = \prod_{s=t-11}^{t-1}(1+r_{i,s}) - 1$, skipping month t, and the 1-month reversal.
- **Differs:** momentum has high turnover. Under a fixed per-order fee this is exactly the kind of signal whose value we expect to shrink. This is an *empirical hypothesis*, to be tested in Layer C.

**Novy-Marx (2013)**, *JFE* 108(1), 1–28 [M].
- **Does:** gross profitability, $GP/A = (\text{REVT}-\text{COGS})/\text{AT}$, predicts returns about as well as book-to-market.
- **Reuse:** the profitability characteristic. It is computable from EDGAR XBRL (subject to the gate).

**Ang, Hodrick, Xing & Zhang (2006)**, *JF* 61(1), 259–299 [M].
- **Does:** low idiosyncratic volatility (the std. of daily FF3 residuals within the month) predicts *higher* returns.
- **Reuse:** the low-volatility characteristic.

**Fama & MacBeth (1973)**, *J. Political Economy* 81(3), 607–636 [M].
- **Does:** two-pass procedure. Run monthly cross-sectional regressions $r_{t+1} = Z_t\gamma_t + u_{t+1}$, then average: $\bar\gamma = T^{-1}\sum_t\hat\gamma_t$, with $\widehat{se} = \hat s(\hat\gamma_t)/\sqrt T$.
- **Reuse:** Phase 2.
- **Differs, and to be derived in Phase 2:**
  - With **characteristics** as regressors there is no errors-in-variables problem. The Shanken correction applies to *estimated betas*.
  - Validity needs a law of large numbers and a CLT for the time series $\{\hat\gamma_t\}$: stationarity plus weak dependence. Serial correlation in $\hat\gamma_t$ calls for Newey–West rather than the iid standard error.
  - Cross-sectional dependence among the residuals is absorbed by the time-series variance of $\hat\gamma_t$, which is the main appeal of FM. This is why **T is the binding sample size**.

**Newey & West (1987)**, *Econometrica* 55(3), 703–708 [M].
- **Equation:** $\hat\Omega = \hat\Gamma_0 + \sum_{j=1}^{L}\big(1-\tfrac{j}{L+1}\big)(\hat\Gamma_j + \hat\Gamma_j^\top)$. The Bartlett weights guarantee $\hat\Omega \succeq 0$.
- **Reuse:** HAC standard errors throughout: IC means, FM, DM.
- 📚 **Study:** bandwidth choice (Andrews 1991 [M]; Newey–West 1994 [M]). Fixed-b asymptotics (Kiefer–Vogelsang 2005 [M]) give better size when T is small.

**Harvey, Liu & Zhu (2016)**, *Rev. Financial Studies* 29(1), 5–68 [M].
- **Does:** treats the factor zoo as a multiple-testing problem. Under their assumptions, new factors need $|t|>3$.
- **Reuse:** reported only as a heuristic (§4 of the plan). The binding correction is the prespecified Holm or Benjamini–Yekutieli procedure.

**Bernard & Thomas (1989)**, *J. Accounting Research* 27 (Suppl.), 1–36 [M].
- **Does:** post-earnings-announcement drift, measured with $SUE_{i,q} = (E_{i,q}-E_{i,q-4})/\sigma(\cdot)$.
- **Reuse:** the earnings-surprise characteristic.
- **Differs:** consensus-based surprises (I/B/E/S) are **not** freely available. A seasonal random-walk SUE from EDGAR is feasible and must be aligned to the filing or announcement date (gate item).

**Cochrane, *Asset Pricing*, rev. ed. (2005), Princeton UP** [M].
- **Equation:** $\mathbb E_t[m_{t+1}R^e_{i,t+1}]=0 \iff \mathbb E_t[R^e_{i,t+1}] = -\mathrm{Cov}_t(m_{t+1},R^e_{i,t+1})/\mathbb E_t[m_{t+1}]$.
- **Reuse:** the SDF interpretation of the conditional autoencoder (advanced track only).

**Data-integrity references** (added for the feasibility gate):
- **Shumway (1997)**, *JF* 52(1), 327–340 [M]: missing delisting returns bias CRSP returns upward, and the bias is concentrated in performance-related delistings.
- **Hou, Xue & Zhang (2020)**, *RFS* 33(5), 2019–2133 [M]: many anomalies fail to replicate once microcaps get value weights.
- **Chen & Zimmermann (2022)**, *Critical Finance Review* 11(2), 207–264 [M; the open-source project is confirmed]. Open-source code for about 319 predictors. Their pipeline is built on CRSP/Compustat, so it does **not** remove our need for free price and fundamentals data. Whether their published signal files are usable without CRSP is to be checked in 0.5.
- **Jensen, Kelly & Pedersen (2023)**, *JF* 78(5), 2465–2518 [V]: a global data set of 153 factors in 93 countries, with factor returns free at jkpfactors.com. These are **factor-level** returns. Firm-level JKP characteristics are built from WRDS data. Usable for Layer B and the Europe robustness check, not as our firm-level panel.

---

## 2. Machine learning and asset pricing

**Gu, Kelly & Xiu (2020)**, "Empirical Asset Pricing via Machine Learning", *RFS* 33(5), 2223–2273 [M].
- **Does:** models $r_{i,t+1} = g^*(z_{i,t}, x_t) + \varepsilon_{i,t+1}$ with $z \otimes x$ interactions, and compares OLS, ENet, PCR/PLS, GLM, RF, GBRT and NN1–NN5.
- **Key equation:** $R^2_{oos} = 1-\sum(r-\hat r)^2/\sum r^2$ (not demeaned).
- **Key results:** stock-level monthly $R^2_{oos}$ is about 0.3–0.4% for the best models. DM tests use cross-sectional average losses.
- **Reuse:** the model menu, the walk-forward design, the $R^2_{oos}$ convention and DM on averaged losses.
- **Differs:** every portfolio result there is frictionless, value- or equal-weighted, and long–short decile based. That is our Layer B, not Layer C.

**Gu, Kelly & Xiu (2021)**, "Autoencoder Asset Pricing Models", *J. Econometrics* 222(1), 429–450 [M].
- **Model:** $r_{t+1} = \beta(Z_t)f_{t+1}+\varepsilon_{t+1}$, with factor-side input $x_{t+1} = (Z_t^\top Z_t)^{-1}Z_t^\top r_{t+1}$.
- **Reuse (advanced):** the architecture. We replace the explicit inverse with a QR/SVD or ridge solve.
- **Differs:** their "predictive $R^2$" uses $\hat\lambda$ = historical factor means. We also consider a regularized $\hat\lambda_t$ on macro states.

**Kelly, Pruitt & Su (2019)**, IPCA, *JFE* 134(3), 501–524 [M].
- **Model:** $r_{i,t+1} = z_{i,t}^\top\Gamma_\alpha + z_{i,t}^\top\Gamma_\beta f_{t+1} + \varepsilon$, estimated by alternating least squares.
- **Identification:** $\Gamma_\beta \mapsto \Gamma_\beta R$, $f\mapsto R^{-1}f$, which motivates the invariant-quantity validation.
- **Reuse:** the linear nesting of the autoencoder (Phase 3, advanced).

**López de Prado (2018)**, *Advances in Financial Machine Learning*, Wiley [M].
- **Reuse:** purging and embargo, and combinatorial purged CV.
- **Differs:** with monthly non-overlapping one-month labels, purging is nearly trivial. Feature windows (e.g., 12-month momentum) do **not** create label overlap: features use only past data. They do, however, create overlap between train and test *features*. This matters only for serial dependence, not for leakage. To be derived formally in Phase 3, not assumed.

**Bailey & López de Prado (2012)**, "The Sharpe Ratio Efficient Frontier", *J. Risk* 15(2) [V]. **Bailey & López de Prado (2014)**, "The Deflated Sharpe Ratio", *J. Portfolio Mgmt* 40(5), 94–107 [V]. **Bailey, Borwein, López de Prado & Zhu (2017)**, PBO, *J. Computational Finance* 20(4) [M].
- **PSR:** $\widehat{PSR}(SR^*) = \Phi\!\Big(\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}{\sqrt{1-\hat\gamma_3\widehat{SR}+\frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\Big)$. This is an *approximation*: it rests on asymptotic normality of $\widehat{SR}$ for iid non-normal returns.
- **DSR:** sets $SR^*$ to the expected maximum of $N$ trials, which is where `experiments/log.csv` feeds in. PBO uses combinatorially symmetric CV.
- **Caveat:** the iid assumption is violated by serial correlation in monthly strategy returns. Lo (2002, *FAJ*) [M] gives the autocorrelation adjustment.

**Grinold & Kahn, *Active Portfolio Management*, 2nd ed. (2000)** [M]. **Clarke, de Silva & Thorley (2002)**, *Financial Analysts Journal* 58(5), 48–66 [M].
- **Fundamental law:** $IR \approx IC\sqrt{BR}$, generalized to $IR \approx TC\cdot IC\sqrt{BR}$.
- **CdST's TC:** in the diagonal-residual-risk case it is the cross-sectional correlation of $\Delta w_i\sigma_i$ with $\alpha_i/\sigma_i$.
- **General Σ, to be derived in Phase 6:** the natural form is the cosine $TC = \frac{\alpha^\top\Delta w}{\sqrt{\alpha^\top\Sigma^{-1}\alpha}\sqrt{\Delta w^\top\Sigma\Delta w}} = \cos\angle(\Sigma^{1/2}\Delta w,\ \Sigma^{-1/2}\alpha)$. *Point to settle:* CdST use a **centered** correlation, while the cosine is **uncentered**. They coincide only under zero-mean conditions (e.g., cross-sectional demeaning of α and dollar-neutral $\Delta w$). A long-only retail portfolio is not dollar-neutral relative to cash, so the normalization must be chosen and justified. That is a material choice to settle in Phase 6.

**Machine learning under trading costs.** These are the closest prior work, added because they bear directly on the gap.
- **Avramov, Cheng & Metzker (2023)**, *Management Science* 69(5), 2587–2619 [V].
  - **Does:** ML profits shrink sharply after excluding microcaps and distressed firms, and further under reasonable trading costs, because of high turnover and extreme positions.
  - **Differs:** costs are proportional, the investor is institutional, and there are no taxes.
- **DeMiguel, Martín-Utrera, Nogales & Uppal (2020)**, *RFS* 33(5), 2180–2222 [V].
  - **Does:** proportional (and price-impact) costs, in a parametric portfolio policy. Costs *raise* the number of jointly significant characteristics (6 → 15), because combining characteristics nets trades.
  - **Reuse:** the netting intuition behind TC.
  - **Differs:** no fixed costs, no taxes, no capital dependence.
- **Jensen, Kelly, Malamud & Pedersen**, "Machine Learning and the Implementable Efficient Frontier", *Review of Financial Studies* 39(10), 3035–3078, 2026, doi:10.1093/rfs/hhag022 (SFI WP 22-63) [V; Crossref, 2026-12-14].
  - **Does:** learns portfolios directly under a trading-cost-aware objective, giving net-of-cost Sharpe at each risk level, plus "economic feature importance."
  - **Reuse:** the framing of "implementable" value. This is the paper our work most needs to position against.
  - **Differs:** costs are price-impact (quadratic in trade size, scaled by wealth), so they **grow** with capital. Our dominant cost is a fixed fee that **shrinks** in relative terms with capital. The capital dependence runs in the opposite direction, which is a substantive point for the gap.
- **Brandt, Santa-Clara & Valkanov (2009)**, *RFS* 22(9), 3411–3447 [M].
  - **Does:** parametric portfolio policies $w_{i,t} = \bar w_{i,t} + \theta^\top \hat z_{i,t}/N_t$.
  - **Reuse:** optionally, as a structured alternative policy class for P3/P5.
- **Novy-Marx & Velikov (2016)**, *RFS* 29(1), 104–147 [M]: anomaly profitability net of effective spreads, and cost-mitigation strategies (buy/hold spreads), which are close in spirit to our P3.

---

## 3. Forecast evaluation and inference

**Diebold & Mariano (1995)**, *J. Business & Economic Statistics* 13(3), 253–263 [M].
- **Equation:** $d_t = L(e_{1,t})-L(e_{2,t})$, $DM = \bar d/\sqrt{\hat\Omega_d/T}\ \xrightarrow{d} N(0,1)$ under $H_0: \mathbb E d_t=0$, for covariance-stationary $d_t$.
- **Caveat:** for *nested* models whose parameters are estimated, the asymptotic distribution is non-standard, which is why Clark–West is needed. Giacomini & White (2006, *Econometrica*) [M] give a conditional-predictive-ability framework that accommodates rolling estimation. 📚

**Clark & West (2007)**, *J. Econometrics* 138(1), 291–311 [M].
- **Equation:** adjusted MSPE, $\hat f_t = (y_t-\hat y_{1,t})^2 - [(y_t-\hat y_{2,t})^2 - (\hat y_{1,t}-\hat y_{2,t})^2]$, with model 2 nesting model 1. Reject for a large one-sided t-statistic.
- **Approximation:** CW report approximately normal behaviour in simulations. It is not an exact result.

**White (2000)**, Reality Check, *Econometrica* 68(5), 1097–1126 [M]. **Hansen (2005)**, SPA, *JBES* 23(4), 365–380 [M]. **Hansen, Lunde & Nason (2011)**, MCS, *Econometrica* 79(2), 453–497 [M].
- **RC:** $\max_k \sqrt T\bar d_k$, with a bootstrap null.
- **SPA:** studentizes, and recentres so that poor models do not inflate the critical value.
- **MCS:** sequential elimination using equivalence tests on loss differences. Note that MCS "equivalence" means *failure to reject equal predictive ability*, which is **not** an equivalence test in the TOST sense. We must not describe MCS membership as "equivalent models."

**Politis & Romano (1994)**, stationary bootstrap, *JASA* 89(428), 1303–1313 [M].
- **Method:** blocks of geometric length with mean $1/p$, so the resampled series is strictly stationary conditional on the data.
- **Reuse:** time-block resampling, and the §9.3 bootstrap. Block length can be chosen automatically by Politis & White (2004, *Econometric Reviews*) with the correction of Patton, Politis & White (2009) [M].
- **Our modification:** the resampled unit is the **month**, keeping the whole cross-section and the signals jointly, so cross-sectional dependence is preserved. All policies share the same resampled index paths (the pairing in §9.3).

**Inference on roots and level sets.** This is central to the break-even region $\mathcal B$.
- **Montiel Olea & Plagborg-Møller (2019)**, "Simultaneous confidence bands: Theory, implementation, and an application to SVARs", *J. Applied Econometrics* 34(1), 1–17 [V].
  - **Does:** the sup-t band $\hat\Delta(C)\pm \hat c_{1-\alpha}\,\hat\sigma(C)$, where $\hat c$ is the $(1-\alpha)$ quantile of $\max_C |\hat\Delta^*(C)-\hat\Delta(C)|/\hat\sigma(C)$. They show it is narrower than Bonferroni and projection bands, and optimal in a minimax-regret sense.
  - **Reuse:** our simultaneous band over the capital grid.
- **Wan, Liu & Bretz**, "Confidence sets for a level set in linear regression", *Statistics in Medicine* 43(6), 1103–1118, 2024, doi:10.1002/sim.9996 (arXiv:2207.04300) [V; Crossref, 2026-12-14].
  - **Does:** inner and outer confidence sets for a level set, built from simultaneous bands.
  - **Reuse:** the principle. With a simultaneous band $[\ell(C),u(C)]$ on a grid $\mathcal C$:

  > **Lemma (to be stated formally in Phase 6).** If $\Pr\{\ell(C)\le\Delta(C)\le u(C)\ \forall C\in\mathcal C\}\ge 1-\alpha$, then with probability at least $1-\alpha$,
  > $$\hat{\mathcal B}_{in} := \{C\in\mathcal C:\ell(C)\ge0\}\ \subseteq\ \mathcal B\cap\mathcal C\ \subseteq\ \hat{\mathcal B}_{out}:=\{C\in\mathcal C: u(C)\ge 0\}.$$
  > The proof is immediate by inclusion on the coverage event.

  - **Why this matters:** it handles zero, one or many crossings without ever forming a "CI for a root," as §9.3 of the plan requires.
  - **Limits:** the statement is about **grid points only**. Extending it to a continuum of $C$ needs a regularity assumption, such as a Lipschitz bound on Δ. Coverage is asymptotic, or holds under the bootstrap's validity conditions. 📚
- **Equivalence testing:** **Schuirmann (1987)**, TOST, *J. Pharmacokinetics & Biopharmaceutics* 15(6), 657–680 [M]. For H3, equivalence at margin $\varepsilon$ is concluded if both one-sided tests $H_0^-:\theta\le-\varepsilon$ and $H_0^+:\theta\ge\varepsilon$ reject at level α.

---

## 4. Risk models

**Bollerslev (1986)**, *J. Econometrics* 31(3), 307–327 [M]: GARCH(1,1).
- **Equation:** $\sigma_t^2 = \omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2$, with $\omega>0$ and $\alpha,\beta\ge0$.
- **Covariance stationarity iff $\alpha+\beta<1$.** Then $\mathbb E\varepsilon_t^2 = \omega/(1-\alpha-\beta)$.
- *Note for the Phase 4 derivations:* **strict** stationarity holds under the weaker condition $\mathbb E\ln(\alpha z_t^2+\beta)<0$ (Nelson 1990, *Econometric Theory* [M]). The two conditions are different and must not be conflated.

**Corsi (2009)**, HAR-RV, *J. Financial Econometrics* 7(2), 174–196 [M].
- **Equation:** $RV_{t+1} = \beta_0+\beta_d RV_t+\beta_w RV^{(w)}_t+\beta_m RV^{(m)}_t+\varepsilon_{t+1}$.
- **Differs:** monthly decisions use the monthly analogue, built from daily squared returns. Free intraday data is unlikely to be available, which is a gate item.

**Patton (2011)**, *J. Econometrics* 160(1), 246–256 [M].
- **Does:** shows that, with a conditionally unbiased but noisy volatility proxy $\hat\sigma^2$, only a specific family of losses ranks forecasts consistently, including MSE and QLIKE: $L(\hat\sigma^2,h) = \hat\sigma^2/h-\ln(\hat\sigma^2/h)-1$.
- **Reuse:** the H3 losses. Because QLIKE is robust in this sense, its DM ranking is meaningful.

**Ledoit & Wolf**, three papers, often conflated [M]:
- (2003) *J. Empirical Finance* 10(5), 603–621: single-factor target.
- (2004a) "Honey, I Shrunk the Sample Covariance Matrix", *JPM* 30(4), 110–119: constant-correlation target.
- (2004b) "A well-conditioned estimator for large-dimensional covariance matrices", *J. Multivariate Analysis* 88(2), 365–411: scaled-identity target, $\hat\Sigma = \hat\delta\,\hat m I + (1-\hat\delta)S$ with $\hat\delta = \min(\hat b^2/\hat d^2, 1)$.
- ⚠️ **Material choice to settle in Phase 4:** the plan says "Ledoit & Wolf (2004)" without naming the target. The derivation of the optimal intensity differs by target. I suggest deriving 2004b (the cleanest derivation) and testing 2003 as an alternative.

**Kupiec (1995)**, *J. Derivatives* 3(2), 73–84 [M]: POF test, as in plan §6. **Christoffersen (1998)**, *International Economic Review* 39(4), 841–862 [M].
- **Independence test:** a likelihood-ratio test of a first-order Markov chain on the hit sequence, against the iid alternative, with transition probabilities $\pi_{01},\pi_{11}$: $LR_{ind}\sim\chi^2_1$.
- **Conditional coverage:** $LR_{cc}=LR_{uc}+LR_{ind}\sim\chi^2_2$, asymptotically.
- **Caveat:** with monthly data and 99% VaR, expected exceptions over 20 years ≈ 2.4. The test has very low power, which must be reported, not glossed over.

**Acerbi & Székely (2014)**, "Backtesting Expected Shortfall", *Risk*, Dec. 2014 [M]. Advanced track only. Their $Z_2$ statistic needs simulated critical values under the model.

---

## 5. Portfolio choice with frictions: the theoretical core

**Classical benchmarks**
- **Markowitz (1952)**, *JF* 7(1), 77–91 [M].
- **Kelly (1956)**, *Bell System Tech. J.* 35(4), 917–926 [M].
- **Merton (1969)**, *Rev. Econ. Stat.* 51(3), 247–257 [M]; **Merton (1971)**, *J. Economic Theory* 3(4), 373–413 [M]. The CRRA Merton share is $\pi^* = (\mu-r)/(\gamma\sigma^2)$, **independent of wealth**.

> **Key structural fact (Proposition, standard).** Under CRRA, with frictionless markets or costs proportional to wealth, the value function is homothetic: $V_t(W) = W^{1-\gamma}v_t$. The optimal *portfolio weights* then do not depend on wealth. An **absolute** fixed fee $F$ breaks homotheticity, because $F/W$ varies with $W$. This is the theoretical reason why $\Delta(C)$ can depend on $C$ at all.
>
> **Corollary, to be proved in Phase 5.** In a frictionless or proportional-cost model, the ratio $CE^A(C)/CE^P(C)$ does not depend on $C$ (homogeneity of degree 1 of CE in initial wealth). The *difference* $\Delta(C)$ still scales linearly with $C$. So the economically meaningful object is the **relative** advantage $\Delta(C)/C$, or the CE return, and any non-constancy in it comes from fixed costs, the progressive tax brackets and contributions.
>
> *Contributions complicate this.* With $C_0$ and $a_t$ both scaled by $k$, homogeneity still holds. With $a_t$ fixed and $C_0$ varied, it does not. The definition of "the capital grid" must state which of the two is meant. ⚠️ **Material, for the pre-registration.**

**Michaud (1989)**, *FAJ* 45(1), 31–42 [M]: mean–variance optimizers are "error maximizers." This motivates §7.6.

**Goldfarb & Iyengar (2003)**, *Math. of Operations Research* 28(1), 1–38 [M].
- **Does:** robust portfolio selection over ellipsoidal uncertainty sets, cast as an SOCP.
- **Equation (plan §7.6):** for $\mathcal U_\mu=\{\hat\mu+Au:\|u\|_2\le\rho\}$, $\min_{u}(\hat\mu+Au)^\top w = \hat\mu^\top w-\rho\|A^\top w\|_2$, by Cauchy–Schwarz with $u^*=-\rho A^\top w/\|A^\top w\|$.

**Proportional costs.**
- **Magill & Constantinides (1976)**, *J. Economic Theory* 13(2), 245–263 [M].
- **Davis & Norman (1990)**, *Math. of Operations Research* 15(4), 676–713 [M].
- **Shreve & Soner (1994)**, *Annals of Applied Probability* 4(3), 609–692 [M].
- **Result:** under CRRA with proportional costs, the no-trade region is a **wedge** in (bond, stock) wealth space. In weights, it is an interval $[\underline\pi,\bar\pi]$ independent of wealth, by homotheticity. Trading is singular control at the boundary.
- **Differs:** our spread $s$ is proportional, but the dominant friction at our capital levels is the fixed fee.

**Fixed costs and impulse control.** ⚠️ The plan's list needs a correction here.
- **Morton & Pliska (1995)**, *Mathematical Finance* 5(4), 337–356 [V].
  - **Does:** the cost of each trade is a **fixed fraction of portfolio value**, not a fixed € amount. They maximize the asymptotic growth rate (log-like). Optimal trading is very infrequent even when costs are small.
  - **Differs:** a wealth-proportional "fixed" cost keeps the problem **homothetic**. It therefore *cannot* generate capital-dependent break-even. Use it for the intuition about infrequent trading, not as a model of our fee.
- **Korn (1998)**, *Finance and Stochastics* 2(2), 85–114 [V].
  - **Does:** strictly positive costs, with a fixed € component plus a proportional component. Impulse control, solved via quasi-variational inequalities (QVIs). Gives an asymptotically optimal solution for **exponential** utility.
  - **Reuse:** the QVI formulation, $\max\{\mathcal L V,\ \mathcal M V - V\}=0$, with intervention operator $\mathcal M V(x)=\sup_{\xi}V(x-\text{trade}(\xi)-F)$.
- **Liu (2004)**, *JF* 59(1), 289–338 [V].
  - **Does:** a **CARA** investor with fixed and proportional costs and multiple uncorrelated assets. The no-trade region is a **box in dollar holdings**: trade to an inner target when a boundary is hit.
  - **Differs:** CARA makes dollar holdings wealth-independent. This is the opposite extreme from CRRA homotheticity, and neither matches our case.
- **Øksendal & Sulem (2002)**, *SIAM J. Control and Optimization* 40(6), 1765–1790 [V]. Added.
  - **Does:** **power (CRRA) utility**, one risky asset, fixed plus proportional costs. The value function is the unique viscosity solution of the QVI, solved numerically.
  - **Reuse:** this is the closest continuous-time analogue of our problem. No closed form exists, which motivates simulation-based policy search (P3/P5) and the warning in plan §7.3 not to assume a symmetric band. 📚 Also see their monograph, *Applied Stochastic Control of Jump Diffusions*, Springer [M].
- **Discrete-time analogue:** (s,S)-type policies in inventory and cash management, e.g., **Constantinides (1976)**, "Stochastic cash management with fixed and proportional transaction costs", *Management Science* 22(12) [M].
  - **Reuse:** the structural intuition for threshold policies under monthly decisions.
  - **Caveat:** optimality of (s,S) policies needs **K-convexity** conditions (Scarf 1960 [M]). These are **not** known to hold with multiple assets, taxes and CRRA. A threshold policy is therefore a *restricted policy class*, not a claim of optimality.

**Fixed costs in single-period optimization**
- **Lobo, Fazel & Boyd (2007)**, *Annals of Operations Research* 152(1), 341–365 [V].
  - **Does:** fixed costs make the problem non-convex. They give a convex relaxation (an upper bound) and a heuristic (a feasible point), and the gap between the two is small in experiments.
  - **Reuse for P4:** report the MIQP solution together with the relaxation bound. The bound certifies the optimality gap whenever the solver is time-limited.
- **Boyd et al. (2017)**, "Multi-Period Trading via Convex Optimization", *Foundations and Trends in Optimization* 3(1) [M]: model-predictive-control formulation. An alternative middle ground between P4 and P5.
- **Gârleanu & Pedersen (2013)**, *JF* 68(6), 2309–2340 [M].
  - **Does:** quadratic (impact) costs and predictable returns. The optimal rule is to trade partially toward an "aim" portfolio that weights expected *future* signals by their persistence.
  - **Reuse:** the intuition that slow-decaying signals are worth more under costs. This links to the prediction-stability metric (plan §5) and to TC.
  - **Differs:** quadratic costs, no fixed costs.

**Taxes**
- **Constantinides (1983)**, *Econometrica* 51(3), 611–636 [M]; **Constantinides (1984)**, *JFE* 13(1), 65–89 [V].
  - **Does:** the tax-timing option: realize losses, defer gains. With unlimited loss deduction and **no wash-sale rule**, it is optimal to realize losses immediately, then sell and repurchase.
  - **Reuse:** a benchmark the two-month rule is designed to defeat.
- **Dammon, Spatt & Zhang (2001)**, *RFS* 14(3), 583–616 [M].
  - **Does:** lifetime consumption and investment with capital-gains taxes, with the tax basis as a state variable, solved numerically. Optimal policies trade off diversification against deferral, and the result depends on age (the step-up at death).
  - **Reuse:** the treatment of basis as state, which corresponds to our lots $L_t$.
  - **Differs:** they use average basis, not FIFO, and US rules. Spain has no step-up; terminal liquidation is a stated convention instead (§7.1(8)).
- **Jensen & Marekwica (2011)**, *J. Economic Dynamics and Control* 35(11), 1916–1937 [V].
  - **Does:** analytical two-period solution with a **wash-sale constraint**. Wash-sale rules can strongly affect the optimal portfolio of investors holding unrealized losses.
  - **Reuse:** the closest theory to our two-month rule.
  - **Differs:** US 30-day rule, one asset, two periods.
- **Marekwica (2012)**, *J. Banking & Finance* [V, title to confirm]: tax timing when loss rebates are limited. Relevant to Spanish offsetting limits (the cross-component offset cap) and the 4-year carryforward, *to be verified in 0.3*.
- **Grinblatt & Keloharju (2004)**, "Tax-loss trading and wash sales", *JFE* 71(1), 51–76 [V]: empirical evidence from Finland, which has no wash-sale rule. Investors realize losses in December and repurchase.

**Spanish law.** These are primary sources, not literature. They are listed for completeness and will be verified in 0.3 and 0.4.
- **Ley 35/2006 (IRPF):**
  - art. 33.5.f: two-month rule for listed homogeneous securities; losses are deferred until the securities are transferred.
  - art. 37.1.a: gains on listed securities.
  - art. 46: savings base.
  - art. 49: offsetting, a cross-component cap and a 4-year carryforward.
  - art. 66 / 76: savings-base rates.
  - art. 80: international double-taxation deduction.
- **AEAT, *Manual práctico de Renta*** (yearly).
- **How the Spanish rule differs from the US wash-sale rule:**
  - The window is longer (2 months vs. 30 days).
  - The deferral attaches to the **remaining or acquired homogeneous securities** and is released when they are sold.
  - The AEAT guidance has explicit partial-deferral cases.
- As far as I found, **no academic paper models the Spanish two-month rule** in a portfolio problem. This is a gap claim, so see the caveat in §7.

**Periodic investment and dollar-cost averaging**
- **Constantinides (1979)**, *J. Financial and Quantitative Analysis* 14(2), 443–450 [V]: DCA is suboptimal relative to adaptive policies.
- **Brennan, Li & Torous (2005)**, "Dollar Cost Averaging", *Review of Finance* 9(4), 509–535 [V]: certainty-equivalent comparison of DCA vs. lump sum.
- **Differs:** classic DCA deploys a **lump sum** over time. Our investor invests an **income stream** as it arrives. The suboptimality argument therefore targets a different choice. For our P0, the periodic plan is the natural default, not a deliberate delay. The interesting asymmetry is institutional: plan buys may cost €0, while discretionary buys and all sells cost €1.

---

## 6. Retail and neobroker investors

- **Barber & Odean (2000)**, "Trading Is Hazardous to Your Wealth", *JF* 55(2), 773–806 [M]: active retail traders underperform, mainly because of trading costs. This motivates H5's comparison against naive rebalancing.
- **Barber, Huang, Odean & Schwarz (2022)**, *JF* 77(6), 3141–3190 [M]: attention-induced herding among Robinhood users.
- **Kalda, Loos, Previtero & Hackethal (2021)**, "Smart(Phone) Investing?", NBER WP 28363 [V]: German bank data. App trading tilts investors toward lottery-type assets and return-chasing; smartphone-bought assets have lower Sharpe ratios.
- **DIW Econ (2022)**, "Hype or New Normal?", a survey of about 216k Trade Republic users [V], and **WHU (2021)**, an execution-quality study of about 100k TR customers [V].
  - ⚠️ Both were **commissioned by Trade Republic**.
  - They may still be a useful *secondary* source for spread and execution-quality assumptions on the trading venue (frictions register 0.3), clearly labelled as industry-funded.
- No academic study I found evaluates **systematic, model-driven** strategies under neobroker fee structures with savings plans.

---

## 7. Gap statement

### What exists

1. **ML return prediction** with credible out-of-sample protocols (GKX 2020/2021; KPS 2019), frictionless.
2. **ML portfolios under trading costs** (Avramov et al. 2023; DeMiguel et al. 2020; JKMP in press). The costs are **proportional or price-impact**, and the investor is institutional. Costs scale with wealth or trade size, so their burden *rises* with capital.
3. **Fixed-cost portfolio theory**, which gives qualitative policy structure (no-trade regions, infrequent trading) under CARA, exponential or log-growth objectives, or one asset (Morton–Pliska; Korn; Liu; Øksendal–Sulem). There are no predictive signals, no taxes and no contributions.
4. **Capital-gains-tax portfolio theory**, including wash-sale constraints (Constantinides; DSZ; Jensen–Marekwica). US rules, few assets, no ML.
5. **Retail and neobroker behaviour** (Barber–Odean; Kalda et al.). Descriptive or behavioural, not normative.

### What is missing

The joint setting appears unstudied:
- an **absolute fixed per-order fee**, which makes CRRA non-homothetic and so makes the value of signals depend on capital, in the *opposite* direction to the impact costs in (2)
- a **buy/sell cost asymmetry** created by fee-free (or €1) scheduled fractional savings plans
- **periodic contributions** that can be directed (P2), creating a near-costless rebalancing channel
- **Spanish IRPF**: progressive savings-base brackets, FIFO, and the two-sided **two-month rule** with partial deferral
- **ML forecasts as the information input**, with the gap between the theoretical $VOI\ge0$ and the *realized* value of an estimated policy measured explicitly
- **inference on the capital-indexed advantage function** $\Delta(C)$: simultaneous bands and inner/outer break-even sets rather than a root CI

### Contribution claims, stated in falsifiable form

- **(C1, theory)** Non-homotheticity under absolute fixed costs, and the resulting capital dependence of relative CE; plus the VOI inclusion proposition and why its empirical counterpart can be negative. Both are modest, standard-technique results whose value is in clean statement and application. **They are not claimed as deep new theorems.**
- **(C2, empirical)** The first estimate, with simultaneous bands, of $\Delta(C)$ and $\mathcal B$ for ML-driven policies under a realistic European neobroker and Spanish tax regime.
- **(C3, methodological)** A layered A → B → C attribution of where predictive value is lost, with the transfer coefficient as the bridge.

### Honest caveats on the gap

- Absence of evidence: my searches covered Google Scholar–indexed venues and RePEc, using queries on fixed commissions, small accounts, ML and wash sales. They did **not** cover:
  - Spanish- and German-language master's or doctoral theses
  - practitioner white papers (e.g., robo-advisor tax-loss-harvesting notes)
  - working papers posted in the last few months

  Before the paper is written, a targeted search of SSRN and Dialnet (Spanish) for "regla de los dos meses" and "planes de ahorro" is needed.
- **Risk to the gap:** a referee may argue the qualitative answer is obvious ("at €50, passive wins"). The defence is that:
  - the *location and sharpness* of any crossing is not obvious
  - the savings-plan asymmetry means a signal-tilted contribution policy (P2 on plan-eligible assets) could beat P0 at **every** capital level if $F_{plan}=0$, and lose everywhere if $F_{plan}=1$
  - the answer is therefore genuinely scenario-dependent

  That is why the fee verification is critical.
- **Risk to feasibility, not to the gap:** a free-data universe may limit the cross-section (Shumway delisting bias, EDGAR coverage from about 2009 onward for XBRL). The data audit (0.5) decides how much of C2 is attainable.

**Verdict:** the gap is real but **narrow and applied**. The project's value lies in rigorous measurement under a realistic, previously unmodelled friction regime, together with clean, correctly scoped propositions, not in new asset-pricing theory. I recommend framing the paper that way.

---

## 8. Points needing a decision (raised by this review)

| # | Point | Where it bites | Material? |
|---|---|---|---|
| 1 | Morton–Pliska's "fixed" cost is proportional to wealth; cite it for intuition only. The core theory references become Korn, Liu and **Øksendal–Sulem**. | Phase 5 theory | No (citation accuracy) |
| 2 | Capital grid: vary $C_0$ with $a_t$ fixed, or scale both? Report $\Delta(C)$, $\Delta(C)/C$, or both? | Estimand of H4; pre-registration | **Yes** |
| 3 | TC normalization: centered (CdST) vs. uncentered cosine, for a long-only, non-dollar-neutral portfolio. | Phase 6 | **Yes** (deferred to Phase 6) |
| 4 | Ledoit–Wolf target: identity (2004b) as primary, single-factor (2003) as robustness? | Phase 4 | **Yes** (deferred to Phase 4) |
| 5 | Break-even inference via inner/outer level sets from a sup-t band, on the grid only. | §9.3 | **Yes**, at pre-registration |
| 6 | Add the papers listed as "Added" above to the bibliography. | — | No (no new scope) |

## 9. Search log (for reproducibility)

Searches run on 2026-11-19 covered:
- the JKMP implementable frontier paper
- Jensen–Marekwica on wash sales
- level-set confidence regions
- neobroker and Trade Republic studies
- DeMiguel et al.
- Brennan–Li–Torous
- ML with fixed commissions and break-even capital (no direct hits)
- Lobo–Fazel–Boyd
- Chen–Zimmermann data requirements
- Avramov–Cheng–Metzker
- Constantinides (1984) and wash sales
- Kalda et al.
- Liu (2004)
- Montiel Olea–Plagborg-Møller
- Bailey–López de Prado (PSR, DSR)
- Korn (1998)
- Jensen–Kelly–Pedersen
- Morton–Pliska
- Øksendal–Sulem
- Grinblatt–Keloharju

## Addendum (2026-12-14): pre-writing gap check

The caveat above required a targeted search before the paper. Three web searches were run on 2026-12-14:
1. ML portfolios with fixed per-order costs, capital-gains tax, savings plans and CE.
2. Spanish-language: "regla de los dos meses", IRPF portfolio optimization, savings plans, neobrokers.
3. SSRN: neobroker fixed commissions, rebalancing, return predictability, small accounts.

**New items found:**
- **Nelson Mc Kenzie, "The Patient Quant: Building a Machine-Learned Portfolio for One Investor, and Measuring What It Is Actually Worth"**, Zenodo, v1, 2026-11-25, DOI 10.5281/zenodo.24527200 [V, record page only; the PDF was not read].
  - **Does:** ML tilts inside a fixed 61-ETF strategic allocation, 2002–2026, for one US-taxed investor; taxable vs tax-advantaged accounts.
  - **Reported:** the forecasting layer adds about −0.02 pp a year (negative in 15 of 20 windows), while a volatility brake adds value. This agrees with our Layer A–C finding.
  - **Differs:**
    - costs are a proportional spread, with no fixed per-order fee stated;
    - no contributions or savings plans;
    - US tax;
    - evaluation by return, Sharpe and drawdown, with DSR, PBO, SPA and RC; no CE differences, bands or pre-registration.
  - It is a self-published book with no peer review stated. Cite it as related work only.
- **Lynch and Tan, "Multiple Risky Assets, Transaction Costs and Return Predictability"** (NYU Stern working paper; allocation and implications) [M: journal version and year to verify before citing].
  - **Does:** dynamic allocation with fixed and proportional costs under return predictability. No-trade regions shrink much less under predictability than under iid returns.
  - It is the closest theory reference for P3 under predictability. No taxes, contributions or ML.
- **The Spanish-language search** returned only tax blogs and guides describing art. 33.5.f LIRPF. These are useful as practitioner context, not literature. **Dialnet was not searched directly**, because the search engine does not index it well; this remains a caveat.

**Verdict:** the gap statement stands. No found study combines an absolute per-order fee, directed periodic contributions, Spanish IRPF with the two-month rule, ML forecasts and inference on Δ(C). The Patient Quant is the nearest applied work, and its forecasting-layer result is consistent with ours.
