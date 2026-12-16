# Diagnosis of the coverage study (evaluation.md §9.4): specification

Status: **draft for approval.** No code is written until this is approved.

## 0. What was observed (run d9095ad, `experiments/phase6/coverage.yaml`)

On 200 synthetic histories ($T=141$, $H=120$, P2 vs P0, γ = 5, $B=M=100$, $M_0=500$):

| $C_0$ | true Δ | mean $\widehat\Delta$ | sd of $\widehat\Delta$ | mean band half-width | half-width / sd |
|---|---|---|---|---|---|
| 100 | 14.5 | 215.2 | 166 | 970 | 5.8 |
| 2,500 | −7.2 | 299.9 | 237 | 1,468 | 6.2 |
| 50,000 | −3,256 | −3,311 | 2,426 | 15,166 | 6.3 |

- **Observed fact:** coverage is 1.00, against a threshold of 0.919, and no band excludes 0.
- **Observed fact:** a calibrated 95% sup-t band over 3 strongly correlated points has a critical value of about 2.0–2.6. So the replicate standard deviation $\hat\sigma$ is about 2.3–3 times the actual spread of $\widehat\Delta$.
- **Observed fact:** the bias $\bar{\widehat\Delta}-\Delta$ is 17–18 standard errors (of the mean over 200 histories) at $C_0=100$ and $2{,}500$. At 50k it is −0.3 s.e.

## 1. Decomposition (what each quantity estimates)

Write $\theta(F)$ for the Δ functional under a monthly law $F$, $F_h$ for the stationary-bootstrap law of history $h$, and $\hat\theta_M(F)$ for its estimate from $M$ inner paths.

- **Point estimate:** $\widehat\Delta=\hat\theta_{M_0}(F_h)$, so
  $$\operatorname{Var}\widehat\Delta=\underbrace{\operatorname{Var}_h\theta(F_h)}_{s^2}+\mathbb E_h\,v_{M_0}(F_h),$$
  where $v_M$ is the inner Monte Carlo (MC) variance.
- **Replicate variance:** $\hat\sigma^2=\operatorname{Var}_b\hat\theta_M(F_{h^*})\approx s^{*2}+v_M$.
  - $s^{*2}$ is the bootstrap analogue of $s^2$.
  - Inner paths are drawn fresh per replicate, so the MC noise adds; it does not cancel.
- **Approximation:** $v_M\approx v_1/M$. This is the delta method for a smooth function of a mean. It is valid only when $W^{1-\gamma}$ has a finite variance and $M$ is large enough for the CLT.
- **Consistency check on the table at $C_0=100$** (arithmetic, not a test):
  - Suppose $s^{*2}\approx s^2$.
  - Then $\hat\sigma^2-\operatorname{Var}\widehat\Delta\approx v_1(1/100-1/500)$.
  - With $\hat\sigma\approx 970/c$ and $c\in[2.2,2.6]$, this gives $v_1/500\approx 2.8\text{–}4.2\times10^4$, against $\operatorname{Var}\widehat\Delta=2.8\times10^4$.
  - That is, $s^2$ is near zero: the spread of $\widehat\Delta$ itself may be mostly MC noise.

## 2. Hypotheses (each an **empirical hypothesis**, stated before any diagnostic run)

- **H-A (MC noise dominates the band).** $v_M\gg s^2$ at $M=100$, so the sup-t band measures inner MC noise, not sampling uncertainty. The design makes the band conservative whenever $M<M_0$. If H-A holds, the over-width is a budget problem, not a failure of bootstrap consistency.
- **H-B (finite-M bias of the CE estimator).**
  - *Approximation (second-order delta method):* with $g(x)=x^{1/(1-\gamma)}$ and $X=W^{1-\gamma}$,
    $$\mathbb E\,\widehat{CE}_M-CE\approx\tfrac12g''(\mu_X)\operatorname{Var}X/M=CE\cdot\frac{\gamma}{2(\gamma-1)^2}\cdot\frac{\mathrm{CV}^2(X)}{M}>0\quad(\gamma>1).$$
  - The bias is upward and ∝ 1/M. It enters Δ through the difference between the two policies.
  - For a log-normal $W$ with $\operatorname{sd}\log W\approx0.3$ it gives only a few euros at $M=500$, so it is *a priori* unlikely to explain 200 €. A heavier lower tail than log-normal would make it larger.
- **H-C (in-sample convexity bias of $\theta(F_h)$).**
  - *Approximation:* $\log CE\approx H\bar r-\tfrac{\gamma-1}{2}H\sigma^2$, where $\bar r$ is the mean monthly log return of the policy's portfolio.
  - Under $F_h$, $\bar r$ is replaced by the history mean $\hat r$, with $\operatorname{Var}\hat r\approx\sigma^2/T$.
  - Since $\exp$ is convex, $\mathbb E_h\,CE(F_h)\approx CE(F)\exp\!\big(H^2\sigma^2/(2T)\big)$.
  - With $H=120$, $T=141$ and $\sigma\approx0.04$, the factor is about $e^{0.08}$, an upward bias of about 8% of each CE.
  - It cancels in Δ only to the extent that P2 and P0 share the same $\hat r$. A concentrated P2 has a larger $\operatorname{Var}\hat r$, which predicts $\mathbb E\widehat\Delta>\Delta$. It does **not** shrink with $M$.
  - This is the prereg caveat ($H/T=0.85$) showing up as bias, and not only as width.
- Ruled out by code reading: a calendar artefact. `build_path` relabels source months as consecutive months from 2000-01 for both the truth and the bootstrap paths (simulator/market.py:67).

## 3. Diagnostics

Every diagnostic uses the frozen world, policies, grid and seeds of `coverage_study.py`, with no change to any estimator. Each run is logged as `purpose = validation`.

### D0. Reproducibility (precondition)

Rerun histories $r=0,\dots,11$ with their original seed children (`kids[1].spawn(200)[r]`).

- **Pass:** `est`, `lower` and `upper` equal the committed jsonl rows bit for bit. If not, stop.

### D1. Finite-M behaviour in the true world (tests H-A's $v_M$ scaling, and H-B)

- Draw $N=20{,}000$ fresh-month paths (P0 and P2, 3 values of $C_0$, CRN) from a new child of a new root seed.
- Split them into disjoint groups of $M\in\{100,500,2000\}$. Per $M$, report:
  - the mean of $\hat\Delta_M$ minus the 10⁵-path truth, with a paired s.e.
  - $\operatorname{sd}\hat\Delta_M$, together with the ratio $\operatorname{sd}\hat\Delta_{100}/\operatorname{sd}\hat\Delta_{500}$ (√5 ≈ 2.24 under the $1/M$ approximation)
  - the share of $\sum X$ carried by the largest path (a tail diagnostic)
- **Reading:**
  - H-B is supported if the bias at $M=500$ is significant and shrinks roughly ∝ 1/M.
  - $\operatorname{sd}\hat\Delta_{100}$ is compared directly with $\hat\sigma$ from D2.

### D2. Variance decomposition on 12 histories (tests H-A)

For each history, after D0:
- (a) Save all $B=100$ replicate Δs, not only the band.
- (b) For the first 20 replicates, rerun the inner step with a second, independent inner seed on the **same** pseudo-history $h^*$. Then $\hat v_M=\tfrac12\overline{(\hat\theta^{(1)}-\hat\theta^{(2)})^2}$ is a nonparametric estimate of the inner MC variance, with no delta method needed.
- Report $\hat\sigma^2$, $\hat v_{100}$, the implied sampling part $\hat\sigma^2-\hat v_{100}$, and its share, as means over the 12 histories with across-history s.e.
- **Reading:** H-A is supported if $\hat v_{100}/\hat\sigma^2\ge0.5$.

### D3. Bias at large $M_0$ on the same 12 histories (separates H-B from H-C)

- Compute one extra point estimate per history with $M_0'=2000$ independent paths, from a new child.
- Report the mean of $\hat\theta_{2000}(F_h)-\Delta$ over the 12 histories, with s.e.
- **Reading:**
  - H-C: the bias is still about 200 € at 2000.
  - H-B: the bias falls to about a quarter.
  - With 12 histories the s.e. is roughly 40–50 €, so a 200 € bias is detectable. A small residual is not, and I would say so.

**Compute.**

| Run | Paths | Estimate |
|---|---|---|
| D1 | 20k paths × 0.23 s | ≈ 6 min on 12 cores |
| D0 + D2 + D3, per history | (500 + 100·100 + 20·100 + 2000) × 0.174 s | ≈ 42 min |
| D0 + D2 + D3, 12 histories | 12 in parallel | ≈ 45–60 min wall |

## 4. What the diagnosis may and may not lead to

- It produces **findings**, not a new procedure.
- If H-A and/or H-C are supported, I will write a separate remedy proposal. Each option is a **material** change to the pre-registered inference, so the choice is yours and would be recorded as a deviation. Possible options:
  - Raise $M$. The main runs already use $M=200$ and $M_0=2000$.
  - Subtract the estimated inner MC variance $\hat v_M$ from $\hat\sigma^2$. This is the nested-simulation variance correction: Sun, Apley & Staum (2011), *Efficient nested simulation for estimating the variance of a conditional expectation*, Oper. Res. 59(4).
  - For H-C, report the bias honestly, or bias-correct by the bootstrap ($2\widehat\Delta-\bar{\widehat\Delta^{*}}$), with its variance cost. Note that the bootstrap bias estimate is itself unreliable when $H/T$ is close to 1.
- Any remedy must then pass a **new** coverage study on **fresh** seeds (a new root seed), so it is not tuned to these 200 histories.
- The committed study stays on record as run, and its formal pass is reported together with this diagnosis.

**To study (rule 10):**
- Nested simulation: Gordy & Juneja (2010), *Nested simulation in portfolio risk measurement*, Mgmt Sci. 56(10); and Sun–Apley–Staum above.
- The bootstrap bias of nonlinear functionals of a mean: Efron & Tibshirani (1993), ch. 10; Hall (1992), §1.4.

## 5. Implementation (after approval)

One batch, about 120 lines: `scripts/phase6/coverage_diagnosis.py`, which reuses `history`, `truth_chunk` and `deltas` from `coverage_study.py`, plus a test of the $\hat v_M$ estimator on a toy case with known MC variance. The results go to `experiments/phase6/diagnosis.yaml` and two `validation` rows in the log.

## 6. Results (run 07c32fe, `experiments/phase6/diagnosis.yaml`)

Per-$C_0$ values are listed for $C_0=100$ / $2{,}500$ / $50{,}000$, with ± one s.e.

- **D0.** Passed: histories 0–11 reproduce the committed rows exactly.
- **D1** (true world, bias against the $10^5$-path truth):

  | $M$ | bias | sd of $\hat\Delta_M$ |
  |---|---|---|
  | 100 | −0.7±2.6 / −6.4±5.8 / −35±165 | 37 / 82 / 2,338 |
  | 500 | −1.3±2.6 / −8.8±6.6 / −204±230 | 17 / 42 / 1,454 |
  | 2000 | −1.3±3.4 / −9.6±8.0 / −329±209 | 11 / 25 / 661 |

  The ratio $\operatorname{sd}_{100}/\operatorname{sd}_{500}$ is 2.25 / 1.97 / 1.61 (√5 ≈ 2.24 under $1/M$). The largest path carries at most 17% of $\sum W^{1-\gamma}$ at $M=100$, so the tails are not degenerate.
- **D2** (12 histories): the replicate sd $\hat\sigma$ is 374 / 585 / 6,879. The inner-noise sd $\sqrt{\hat v_{100}}$ is 98 / 259 / 5,801. The inner share of $\hat\sigma^2$ is 0.06±0.01 / 0.17±0.04 / 0.70±0.09. This leaves a bootstrap sampling sd $s^*$ of 360 / 525 / 3,697.
- **D3** (point estimate on 2,000 paths, 12 histories): bias against the truth is 187±63 / 293±92 / −887±711, versus 201 / 307 / −55 at $M_0=500$ over 200 histories.

**Readings (by the §3 rules fixed before the run):**
- **H-B is not supported.** The finite-M bias is indistinguishable from 0 at every $M$ and $C_0$. The D3 bias does not shrink with $M_0$.
- **H-A is not supported at $C_0=100$ and $2{,}500$** (shares 0.06 and 0.17). It is supported at $50{,}000$ (share 0.70).
- **H-C is supported at $C_0=100$ and $2{,}500$** in its testable part: the bias belongs to $\theta(F_h)$ itself (about 3 s.e. at $M_0'=2000$) and is not MC error. D3 does **not** confirm the convexity *mechanism*, only that the bias does not come from the inner estimator.

**New finding (not among the hypotheses):**
- The actual across-history sd of $\theta(F_h)$ is about 165 / 234 / 1,941. This is the 200-history spread of $\widehat\Delta$ minus the true-world MC variance at $M=500$. The 12-history sd at $M_0'=2000$ (218 / 320 / 2,463) is a noisier cross-check.
- So the outer bootstrap overstates the sampling sd by roughly **1.7–2.3×** at every $C_0$ ($s^*/s$).
- This, more than inner noise, is why the band is wide at small $C_0$. At 50k both effects contribute.
- *Empirical hypothesis, not tested:* it is the same $H/T=0.85$ problem as the bias. $\theta$ depends on almost the whole history, so the stationary bootstrap of $\theta(F_{h^*})$ around $\theta(F_h)$ does not mimic $\theta(F_h)$ around $\theta(F)$. If so, both $s^*/s$ and the bias should move toward 1 and 0 as $H/T$ falls.

**What this does and does not justify:**
- It justifies saying that the pre-registered procedure is **valid but very conservative** here (coverage 1.00, no power), and that its point estimate is **biased** at small $C_0$ by about 1 sampling sd.
- More inner paths would not fix either problem, except the inner-noise part at 50k.
- It does **not** identify the cause of the over-dispersion or the bias.
- It does **not** license any recalibration. Shrinking the band without removing the bias could undercover, because the bias is about 1.1–1.3 $s$.

## 7. D4: does the problem scale with $H/T$? (addendum, written before any D4 run)

**Hypothesis under test** (from §6): both the over-dispersion $s^*/s>1$ and the bias of $\theta(F_h)$ come from the horizon being close to the history length ($H/T=0.85$).

**Design.** The world, policies, grid, γ, $T=141$ and the block-length rule are unchanged; only $H\in\{24,60,120\}$ varies ($H/T=0.17,0.43,0.85$). The root seed is 20261123, with fresh histories that are not the study's.
- **Truth:** $10^5$ fresh-month paths for $H=24$ and $60$. For $H=120$, the committed truth is reused (same world and policies).
- **Actual spread $s$ and bias** (200 histories per $H$, each the same history across $H$):
  - On each history, compute two independent point estimates $e_1,e_2$ with 250 paths each, and set $\widehat\Delta=(e_1+e_2)/2$.
  - The inner variance of $\widehat\Delta$ is $\hat v/2$, with $\hat v=\tfrac12\overline{(e_1-e_2)^2}$ (`paired_mc_variance`). Then $s^2=\operatorname{Var}_r\widehat\Delta-\hat v/2$.
  - This measures the MC noise on the actual histories, where §6 used true-world noise.
  - Bias: $\overline{\widehat\Delta}-\Delta$.
- **Bootstrap spread $s^*$** (the first 12 of those histories): $B=100$ replicates of $M=100$ paths, with 20 repeats on the same pseudo-history (as in D2). Then $s^{*2}=\overline{\hat\sigma^2-\hat v_{100}}$.
- **Standard errors:** resample histories (2,000 draws; the 200 and the 12 are resampled independently) for $s$, $s^*$, $s^*/s$ and $(\text{bias})/s$. The truth's s.e. is added in quadrature to the bias s.e.

**Reading rule (fixed now):**
- **Supported:** at $C_0=100$ and $2{,}500$, both $s^*/s$ and $|\text{bias}|/s$ fall from $H=120$ to $H=24$, each by more than 2 s.e. of the difference. The 50k point is reported but not used, because inner noise dominates there.
- **Not supported:** neither falls by more than 2 s.e.
- **Mixed:** anything else.

**What it can lead to:**
- Findings only. $H=120$ is the pre-registered horizon, so any change of design or interval is a material decision for you and a logged deviation, followed by a fresh-seed coverage study.

**Compute.** Path cost scales with $H$. That gives about 12k / 30k / 43k CPU-s for $H$ = 24 / 60 / 120, so about 2 hours on 12 cores.

## 8. D4 results (run 5ae7aa1, `experiments/phase6/horizon.yaml`)

Per-$C_0$ values are listed for $C_0=100$ / $2{,}500$ / $50{,}000$, with ± one s.e. (history resampling, §7).

| $H$ ($H/T$) | $s$ | $s^*/s$ | bias$/s$ |
|---|---|---|---|
| 24 (0.17) | 6.7 / 12.6 / 147 | 1.34±0.10 / 1.63±0.18 / 2.2±2.3 | 0.14±0.07 / 0.19±0.10 / −0.18±0.32 |
| 60 (0.43) | 32 / 51 / 535 | 1.57±0.16 / 1.57±0.19 / 0.18±0.44 † | 0.58±0.08 / 0.70±0.09 / −0.17±0.13 |
| 120 (0.85) | 161 / 227 / 1,775 | 2.50±0.33 / 2.64±0.34 / 1.64±0.31 | 1.09±0.08 / 1.19±0.08 / −0.11±0.10 |

† At $H=60$, $C_0=50{,}000$, the subtraction estimate $s^{*2}$ is ≤ 0 in 45% of resamples, so this cell is not informative. The other NaN shares are ≤ 4%.

- The $H=120$ row reproduces §6 on fresh histories: $s$ is 161 / 227 versus 165 / 234 there, and the bias is 176 / 269 versus 201 / 307 at $M_0=500$.
- **Differences, $H=120$ minus $H=24$** (paired: the same history resample at both horizons, 2,000 draws):
  - $s^*/s$: 1.16±0.33 and 1.01±0.37 at $C_0=100$ and $2{,}500$ ($z=3.5$, $2.8$).
  - $|\text{bias}|/s$: 0.95±0.07 and 1.00±0.10 ($z=13.6$, $10.0$).
  - Treating the two horizons as independent gives the same verdict ($z\ge2.6$).
  - The paired computation was run in an ad hoc analysis script. It reuses `horizon_diagnosis.summarize`'s statistics on the committed `horizon_histories.jsonl`.

**Reading (by the §7 rule fixed before the run): Supported.** At $C_0=100$ and $2{,}500$, both quantities fall from $H=120$ to $H=24$ by more than 2 s.e.

**What this does and does not justify:**
- **It justifies:** in this synthetic world, the bias of $\theta(F_h)$ and the bootstrap's over-dispersion both grow with $H/T$. The bias is roughly proportional to it: bias$/s$ ≈ 0.15 / 0.6 / 1.1 at $H/T$ = 0.17 / 0.43 / 0.85. The pre-registered $H=120$ on $T=141$ is the worst of the three settings.
- **It does not justify:**
  - Calling $H/T$ the *only* cause. At $H=24$, $s^*/s$ is still 1.34±0.10 and 1.63±0.18, well above 1. So a residual over-dispersion remains that horizon alone does not explain, plausibly from block resampling of a short $T$.
  - Claiming the band has nominal coverage at $H=24$. No coverage study was run there.
  - Anything about $C_0=50{,}000$.
  - Any change to the confirmatory design. That remains a material decision for the user (§7), followed by a logged deviation and a fresh-seed coverage study.

## 9. Coverage study at $H=24$ (D-009; specification, written before any run)

**Purpose.** This is the §9.4 acceptance test (`evaluation.md`) for the secondary horizon. A pass licenses reporting $H=24$ bands. It does not change $H=120$.

**Design.** Everything is identical to the committed study (`coverage_study.py`, run `d9095ad`) except two things: the horizon and the root seed.
- World, policies P0 vs P2, $C_0\in\{100, 2{,}500, 50{,}000\}$, $F=1$, $F_{plan}=0$, $s=0.001$, tax on, $\gamma=5$, $T=141$, and the block-length rule are unchanged.
- $H=24$.
- 200 histories; $B=100$ outer replicates of $M=100$ inner paths; point estimate on $M_0=500$ paths; sup-t band at level 0.95 over the 3 grid points.
- **Truth:** $10^5$ fresh-month paths of 24 months, recomputed under the new seed. As a cross-check, it should agree with the D4 truth (−5.97 / −18.88 / −658.0) within about 2 combined s.e.
- **Root seed** 20261124. It differs from the study's (20261121) and from D1–D4's (20261122, 20261123).
- Outputs go to `experiments/phase6/h24/`, so that the committed $H=120$ files are not touched.

**Acceptance (unchanged from §9.4).**
- The test passes if coverage ≥ $0.95-2\sqrt{0.95\cdot0.05/200}\approx0.919$. Coverage is joint over the 3 grid points.
- A failure means: stop and report, and $H=24$ is not reported with bands.

**Reported alongside, pre-stated, with no pass/fail role:**
- Mean band width per $C_0$.
- The share of bands that exclude 0 at each $C_0$. This is the power-like quantity whose absence made the $H=120$ study uninformative.
- bias$/s$, with $s$ estimated as in §6.

**Expected (empirical hypothesis, from D4):**
- Coverage passes, but stays above 0.95 because $s^*/s\approx$ 1.3–1.6 remains at $H=24$.
- Bias is ≲ 0.2 $s$.

A conservative pass is still a pass under the pre-registered rule. The note on results will say how conservative it is and will not claim nominal coverage.

**Implementation (one batch, after approval).**
- `coverage_study.py` gains `--horizon` (default 120) and `--seed` (default 20261121). They are passed to `truth_chunk` and to the `Setting` in place of the module constants, so the defaults reproduce run `d9095ad` exactly.
- Checks:
  - a smoke run;
  - a D0-style check that the default arguments reproduce committed histories 0–2;
  - the existing tests.
- One `validation` row is written to `experiments/log.csv` (scenario `coverage-H24`).

**Compute.** Path cost scales with $H$, so about 1/5 of the 9-hour $H=120$ study plus per-path overhead: roughly 2.5–3 hours on 12 cores.

## 10. $H=24$ coverage results (run 94f6cfd, `experiments/phase6/h24/coverage.yaml`)

Per-$C_0$ values are listed for $C_0=100$ / $2{,}500$ / $50{,}000$. Seed 20261124; 200 histories; $B=M=100$, $M_0=500$.

- **Acceptance (§9): pass.** Coverage is 1.00 (200/200), against a threshold of 0.919.
- **Truth:** −6.34±1.32 / −19.8±3.5 / −661±52. This agrees with D4 (−5.97 / −18.9 / −658) within 1 s.e. The s.e. shown is the conservative unpaired one.
- **Bias:** 1.6±1.4 / 3.9±3.7 / −23±57. None differs from 0 by more than 1.1 s.e. Divided by D4's $s$ (6.7 / 12.6 / 147), bias$/s$ is 0.24 / 0.31 / −0.15, against 1.09 / 1.19 / −0.11 at $H=120$.
- **Mean band width:** 51 / 165 / 3,326, which is 7.6 / 13 / 23 $s$.
  - For comparison, a sup-t band with the correct spread and no inner noise would be about $2\times2.4\,s\approx4.8\,s$ wide.
  - **No band excludes 0 at any $C_0$.**
- **Inner-noise share** (*approximation*):
  - Method: take $\operatorname{Var}_r\widehat\Delta_{500}-s_{D4}^2$ as the inner variance at $M_0=500$, and scale it by $1/M$ (D1 supported $1/M$ scaling at $H=120$, not checked at $H=24$).
  - Result: the inner share of the replicate variance at $M=100$ is about 0.28 / 0.65 / 0.79, against 0.06 / 0.17 / 0.70 at $H=120$.
  - At $H=24$ the sampling spread $s$ shrinks far more than the per-path MC noise. So inner noise, not the outer bootstrap, now drives most of the band width at $C_0\ge2{,}500$.

**Reading.** By the pre-registered rule, the $H=24$ procedure passes. $H=24$ bands may be reported for the secondary analysis under D-009, labeled conservative, and with no claim of nominal coverage.

**What this does and does not justify:**
- **It justifies:** at $H=24$ the point estimate is approximately unbiased, which is the main gain over $H=120$. The band is valid and conservative in this world.
- **It does not justify a statement about power.**
  - Here $|\Delta|$ is only about 0.9 / 1.6 / 4.5 $s$, so even a correctly sized band would rarely exclude 0 at the two smaller $C_0$. "No band excludes 0" therefore reflects both the width and a small true effect.
  - Narrower bands would need a larger inner $M$, mainly at $C_0\ge2{,}500$. Changing $M$ is a budget and design decision for the user, and is not made here.
