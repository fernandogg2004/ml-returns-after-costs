# Deep return forecasting (NN1–NN5, conditional autoencoder): results

> Spec: `docs/math/deep_forecasting.md` (approved 2026-12-15). Code frozen at `af17af0`, the commit of the single run on 𝒪. Outputs: `experiments/deep/`. Log rows: phase "D" (T1, T2, trials) and phase "S" (search adjustment, run `15e6415`), appended before the results were read.
>
> **Exploratory, with rules fixed in advance.** 𝒪 had already been searched with 21 signals. 𝓔 was not used; 𝓗 is spent and was not used.

**Result in one sentence:** on 2000–2023, neither deep model shows a detectable rank IC or a detectable gain over ridge after the Holm correction, and the design could have missed a real but small improvement.

## 1. Sample and models

- Origins 2000-01 … 2023-08, $T=284$ months, 49 industries, 13,916 industry-months. 24 yearly refits, 88 configurations each (2,112 trials logged), 5 seeds averaged.
- **NN\*** is the network and **CA\*** the conditional autoencoder with the lowest validation loss each January. Every forecast, ridge included, is demeaned by month (Lemma 1).

## 2. Tests on 𝒪

One-sided tests, Newey–West lag 5, Holm over the two models. Intervals are individual 90% intervals, **not** adjusted for two models.

| Test | Model | Estimate | 90% interval | p | Holm p | Rejected at 5%? |
|---|---|---|---|---|---|---|
| T1: mean rank IC > 0 | NN\* | 0.0181 | [−0.0029, 0.0391] | 0.078 | 0.102 | no |
| T1 | CA\* | 0.0249 | [−0.0002, 0.0499] | 0.051 | 0.102 | no |
| T2: $R^2_{oos}$ gain over ridge, points | NN\* | +0.07 | [−0.23, +0.37] | 0.347 | 0.347 | no |
| T2 | CA\* | +0.18 | [+0.02, +0.35] | 0.033 | 0.067 | no |

The fixed-$b$ version of T1 does not reject either (critical value 1.671; $t$ = 1.42 and 1.63).

**Search adjustment** (stationary bootstrap, $B=10{,}000$; size measured at the data's own dependence):

| Version | Candidates | $p_{RC}$ | $p_{SPA_c}$ | stepM set | Measured size at 5% (RC / SPA$_c$) |
|---|---|---|---|---|---|
| IC vs 0 | 29 | 0.464 | 0.519 | empty | 5.0% / 7.0% |
| MSE vs the zero forecast | 13 | 0.876 | 0.815 | empty | 7.9% / 6.6% |

Measured sizes above 5% mean the tests reject slightly too easily, so the non-rejections are not caused by the size error. The candidate with the largest studentized IC is OLS-3, not a deep model.

## 3. What the simulations said beforehand

- **V5 failed as written, and 𝒪 was run anyway by the author's decision, taken before the run.** On simulated data with a purely *linear* signal, NN\* trails ridge by 0.0020 of $R^2$ (3.8 Monte Carlo s.e.; the rule allowed 3). The diagnosis found no sign of a coding error: with almost no noise the network recovers the signal (slope 0.999). With noise its forecasts vary more than ridge's and are shrunk more, and the gap does not vanish at 1,200 training months. **So where the truth is linear, T2 is tilted slightly against NN\*.**
- **V6 failed as first written; its rule was corrected.** The angle to the true factor space does not fall with $T$, because the limit comes from the number of industries. CA matches the best linear map at every $T$. This also exposed a blind spot: CA cannot recover a factor whose loadings are uncorrelated with every characteristic (Proposition 4).
- **V7 passed:** on returns permuted within the month, the mean IC is −0.001 (NN\*) and −0.003 (CA\*), both within 1 s.e. of 0.
- **V9, power:** with a planted signal of IC 0.050, stronger than planned, NN\* and CA\* reached mean ICs of only 0.009 and ridge 0.014. After Holm, T1 rejected in 0 of 8 (NN\*) and 1 of 8 (CA\*) repetitions, and T2 in none. The planted signal was one third linear by coefficient and its nonlinear part was an interaction, so this power figure is specific to that design, and eight repetitions are few.

## 4. Descriptive (not tested)

| | $R^2_{oos}$ vs zero, points | vs ridge, points | IC 2000–2011 | IC 2012–2023 | Rank stability |
|---|---|---|---|---|---|
| NN1 | −0.26 | −0.10 | 0.006 | 0.023 | 0.70 |
| NN2 | −0.05 | +0.11 | 0.004 | 0.021 | 0.68 |
| NN3 | −0.08 | +0.08 | 0.001 | 0.025 | 0.66 |
| NN4 | −0.10 | +0.06 | 0.005 | 0.019 | 0.61 |
| NN5 | −0.16 | +0.00 | 0.016 | 0.014 | 0.58 |
| **NN\*** | −0.09 | +0.07 | 0.010 | 0.027 | 0.66 |
| **CA\*** | +0.02 | +0.18 | 0.019 | 0.031 | 0.81 |
| CA, macro premia | −0.38 | −0.22 | 0.006 | 0.049 | 0.76 |
| Ridge (M3) | −0.16 | 0 | 0.024 | 0.025 | 0.63 |

- **CA\*'s gain over ridge is not a gain over "no forecast".** Ridge is worse than the zero forecast on squared error; CA\* is level with it (+0.02 points). In rank terms CA\* (IC 0.0249) and ridge (0.0245) are the same to three decimals, and their rankings are close (mean rank correlation 0.83).
- **NN\* is unstable.** The spread of one industry's forecast across seeds (24 bp) is nearly as large as the spread across industries (29 bp). Without the three months with the largest absolute differences, its gain over ridge falls from +0.07 to +0.00 points. For CA\* it goes from +0.18 to +0.16, and the seed spread is 4 bp.
- **Explaining is not predicting.** Given next month's managed-portfolio returns, the CA\* factors reconstruct 27% of the variation in relative returns; the forecast explains 0.02%.
- **Model Confidence Set over M0–M5, NN\* and CA\*:** every model is retained, including the zero forecast.
- **Choices.** NN\* picked every depth at some point (3 and 5 layers most often, 7 years each) and the largest penalty in 13 of 24 years, so the grid edge still binds. CA\* picked one hidden layer or none in 6 years and $K=5$, the largest, in 10. In 4 years CA\*'s validation loss was no better than that of the zero forecast.
- **Development block, 1990–1999 (not evidence).** There the ICs were about 0.07 for both models and both beat ridge at Holm p 0.048. Those scores had been seen when the one revision of the settings was made. They fell to 0.02–0.025 on 𝒪; ridge fell from 0.051 to 0.025 too, so part of the drop is the period and not overfitting.

## 5. What this does and does not justify

**Justifies:**
- Under rules fixed beforehand, there is no statistically detectable evidence on 2000–2023 that these two models rank industry returns better than chance, or forecast them better than ridge.
- Adding them to the search leaves the overall conclusion unchanged: over 29 signals, the data are compatible with none having a positive mean IC.
- By the approved rule (spec §7, decision 5), no policy evaluation is proposed: T1 did not reject.

**Does not justify:**
- "Deep learning adds nothing here." No equivalence margin was set, and before the run 80% power needed a true IC of about 0.040 or a gain of about 0.53 points. The simulations point the same way.
- "The autoencoder beats ridge." Its unadjusted p-value is 0.033, its Holm p-value 0.067, and it does not survive the search adjustment.
- Any claim about after-cost value, single stocks, other characteristics or other architectures. Published results for these models use thousands of individual stocks; this panel has 49 industries and 8 characteristics.

## 6. Disclosure

1. **One revision on the development block** (spec §4): epoch cap 400 for CA and a larger penalty in both grids, decided after its first test scores were visible.
2. **Both simulation rules that failed, V5 and V6, are recorded as failed** in spec §6. V6's rule was changed afterwards; V5's was not.
3. **Deviation D-014.** Comparing outputs showed that the snooping code counted the elastic net as constant in 36 months instead of 84. The 29-candidate test had already been run and read ($p_{SPA_c}$ 0.517); the rerun gives 0.519. The earlier 21-candidate result moves from 0.466 to 0.469.
4. **Freeze.** The full test suite had not been run before the freeze commit, and it crashed: PyTorch and SCIP cannot share a process on Windows (two copies of an OpenMP library). The cause was found, and all tests passed in two processes, before 𝒪 was run. No code changed between the freeze and the run.
5. **Batch size.** Several code batches of this phase exceed the 150-line guideline.
6. **Sources.** Only Gu, Kelly & Xiu (2020) was read in full text; the architecture of the autoencoder follows a secondary description of Gu, Kelly & Xiu (2021), and the tuning grids are ours.
