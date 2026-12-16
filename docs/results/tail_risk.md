# Tail risk: expected-shortfall backtests and a CVaR target — results

> Spec: `docs/math/tail_risk.md` (approved 2026-12-15). Outputs: `experiments/tail/`. Log rows, phase "T": calibration `77b93cfe3e70` and `468e8cd7b11c`; diagnostic `465be6350d28`, `f8672e807c6b`, `7abf81a2ed73`; exploratory `b5fbaea2eadd`, `22e01fc331bb`.
>
> **Evidence status.** Nothing here is pre-registered. Part A is a diagnostic whose decision rule was fixed before the run. Part B is **exploratory**: 𝓔 was already used for H4 and H5. 𝓗 was not touched.

## 1. Summary

- **Part A.** Neither market model's 97.5% expected shortfall is rejected on 2000–2023. Only 3 losses exceeded VaR where 7.1 were expected, so the point estimates lean towards overstated risk, not understated.
- **Part B.** Replacing the mean–variance (MV) target with a CVaR target changes the holdings a lot, but no certainty-equivalent difference can be detected at any starting capital. On the single realized path the worst months were milder in most cases, and growth was lower for small starts.

## 2. Checks on simulated data

V1, V2, V4 and V7 pass in the test suite. V3 and V6 are in `sim_checks.csv`.

| Check ($T=284$) | $Z_2$ rejects | $Z_1$ rejects |
|---|---|---|
| Size, normal model correct | 4.7% | 4.9% |
| Size, $t_5$ model correct | 5.2% | 4.6% |
| Normal forecast, true variance 1.5× larger | 87% | 18% |
| Normal forecast, true variance 2× larger | 99.8% | 55% |
| Normal forecast, $t_3$ data with the same variance | 14% | 77% |
| V6: GARCH-t re-estimated yearly on GARCH-t data | 6.0% (MC s.e. 1.2) | 6.3% |
| V6: GARCH-N re-estimated yearly on the same data | 13.5% (MC s.e. 1.7) | 41% |

- **Blind spot.** $Z_2$, the statistic in the decision rule, detects understated variance well but rarely detects fatter tails at the same variance: exceedances are then fewer but larger, and $Z_2$ nets the two.
- **Label required by V6.** GARCH-N's 13.5% is above the 10% limit, so its $Z_2$ p-values are **not size-correct**. The error is towards rejecting too often, and GARCH-N is not rejected below.
- **Deviation from V5.** The spec asked for 1e-9 agreement with the brute-force CVaR solution. The target weights agree only to about 1e-6, because the tie-break step uses the 1e-9 objective slack. The tests use 1e-6.

## 3. Part A: market ES at 97.5% on 𝒪

Origins 2000-01 … 2023-08, $T=284$.

| Model | Exceedances (7.1 expected) | $Z_2$ | p (Holm) | $Z_1$ | p($Z_1$) | Decision |
|---|---|---|---|---|---|---|
| GARCH-N | 3 | +0.600 | 0.959 (1.0) | +0.053 | 0.82 | not rejected |
| GARCH-t | 3 | +0.637 | 0.968 (1.0) | +0.141 | 0.95 | not rejected |

- Positive values mean realized tail losses were smaller than forecast. Most of $Z_2$ comes from having few exceedances; on the 3 exceedances, the average loss was 5% (GARCH-N) and 14% (GARCH-t) below the forecast ES.
- The direction matches the conservative VaR that Phase 4 attributed to the zero-mean assumption. The test is one-sided against understated risk, so it does not test whether risk is overstated.

**Comparison of the two models (descriptive).** The joint VaR–ES loss (FZ0) is lower for GARCH-N: −2.325 against −2.269, difference −0.056, HAC s.e. 0.011, $t=-4.9$. This reverses the Phase 4 variance ranking, where GARCH-t was best. Two cautions:
- In a month without an exceedance, FZ0 falls as the forecast ES falls. With fewer exceedances than expected, it therefore favours the model with the lower ES. This is a reading of the formula, not a tested explanation.
- The monthly t forecast uses the daily ν, an approximation flagged in the spec.

**Industries (descriptive).** $Z_2$ rejects for 1 of 49 industries with GARCH-N and 0 with GARCH-t (median p 0.57 and 0.69). FZ0 prefers GARCH-t in 25 of 49. Industries are strongly dependent, so these are not 49 independent tests.

## 4. Part B: the CVaR target

### 4.1 The target

- The rule chose $\lambda=0.25$, **the smallest value on the approved grid**. On 𝒦 its median ex-ante monthly volatility is 3.64%, against 3.79% for MV, so the match is about 4% short and a smaller λ might have matched better. The grid was not extended. On the 141 𝓔 origins the two medians are equal (3.47%).
- The portfolios are very different. The L1 distance between the targets exceeds 0.10 at all 141 𝓔 origins, with median 1.06 (the maximum possible is 2). Both hold 6 industries at the median.

### 4.2 Certainty equivalent on bootstrap paths

ΔCE = CE(CVaR version) − CE(MV version), in euros after 10 years, γ = 5, €100 a month, scenario S1. Brackets are 95% sup-t bands, simultaneous over the ten starting amounts within each policy. P0 is identical in both runs, which confirms that the paths are paired.

| Start | P2 | P3 |
|---|---|---|
| €50 | −1,407 [−4,893, 2,079] | −915 [−3,832, 2,002] |
| €1,000 | −1,589 [−5,663, 2,486] | −868 [−4,230, 2,494] |
| €10,000 | −2,148 [−10,945, 6,649] | −711 [−8,092, 6,671] |
| €50,000 | −3,130 [−36,188, 29,928] | −413 [−26,745, 25,919] |

- All 20 bands contain zero. All 20 point estimates are negative: −2% to −7% of the MV version's CE for P2, and −0.3% to −4.5% for P3. The 20 estimates share the same return history, so their common sign is not independent evidence.
- CE is not what the CVaR target maximizes. A lower CE would not show that the CVaR target fails at its own objective.

### 4.3 The realized path 2012-01 … 2023-09 (descriptive)

One path of 141 months. ES 10% averages the 15 worst months and ES 2.5% the 4 worst.

| Policy, start | Target | Annual return (TWR) | Max drawdown | Turnover | ES 10% | ES 2.5% |
|---|---|---|---|---|---|---|
| P2, €1,000 | MV | 10.9% | 20.4% | 0.28 | 6.4% | 11.0% |
| | CVaR | 10.3% | 20.1% | 0.26 | 5.8% | 9.8% |
| P3, €1,000 | MV | 10.9% | 19.6% | 0.28 | 6.3% | 10.5% |
| | CVaR | 9.6% | 20.9% | 0.31 | 5.8% | 9.4% |
| P2, €50,000 | MV | 8.9% | 21.5% | 0.18 | 6.1% | 11.4% |
| | CVaR | 10.3% | 20.1% | 0.19 | 6.5% | 11.7% |
| P3, €50,000 | MV | 9.2% | 20.4% | 0.33 | 6.4% | 11.5% |
| | CVaR | 9.1% | 20.8% | 0.62 | 6.6% | 10.3% |

Number of the ten starting amounts at which the CVaR version is **lower**:

| Policy | ES 10% | ES 2.5% | Max drawdown | Turnover | TWR |
|---|---|---|---|---|---|
| P2 | 8 | 9 | 6 | 8 | 6 |
| P3 | 9 | 10 | 3 | 7 | 7 |

- The worst months were usually milder with the CVaR target. Drawdown shows no consistent improvement.
- TWR is lower with the CVaR target for starts up to €2,500 and higher from €5,000 to €25,000.
- P2 and P3 give identical results at €2,500, €5,000 and €10,000 with either target, so those rows are not separate evidence.

## 5. Provenance

- **Part A** ran on clean code, `3e98f57`.
- **Part B** logged `647a44c`, read at the end of the run. It started on `b9a4925`; the commits in between added only result files and log rows, no code. The MV jobs it is paired with are the Phase 6 confirmatory jobs (SHA-256 `684c93813c0d659e`, as in `experiments/phase6/confirmatory.yaml`).
- **The calibration is logged twice** with the same config hash and identical results. The first run used code whose commit a format hook had blocked; the second is marked `-dirty` only because `log.csv` already held the first row. It counts as one configuration tried.

## 6. What this does and does not justify

**Justifies:**
- Under the fixed rule, the data give no evidence that the Phase 4 market models understate 97.5% ES on 2000–2023.
- With the approved λ rule, switching to a CVaR target gives no detectable change in certainty equivalent for P2 or P3 on 𝓔.

**Does not justify:**
- "The ES forecasts are correct." There are 3 exceedances, and the test rarely detects fat tails at equal variance.
- "GARCH-N is the better risk model." The FZ0 comparison is descriptive and conflicts with the variance ranking.
- "The two targets are equivalent." No margin was set, and the bands allow differences of thousands of euros either way.
- "The CVaR target reduces tail risk." The milder worst months come from one path and 4 to 15 observations, with no test.
- Any claim about other values of λ or β, or any confirmatory claim about CVaR policies. That would need new data.
