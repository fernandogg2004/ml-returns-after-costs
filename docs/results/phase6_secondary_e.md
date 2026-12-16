# Phase 6(h3): secondary and exploratory runs on 𝓔 (secondary_runs.md)

Written after every h3 run was logged. Nothing here revises H4 or H5: the confirmatory note (`phase6_confirmatory_e.md`) stands, and where a secondary disagrees, both are reported (`secondary_runs.md`, preamble).

**Runs and outputs:**

| part | code | outputs | log rows |
|---|---|---|---|
| 22 scenarios (§2, §3) | `b5b37a1`; `f0` rerun on `de82334` (D-011) | `6eba945`, `0a0cd2b`: `experiments/phase6/secondary/*.yaml`, `*_ce.parquet` | 3 `secondary` + 4 `reported` per scenario |
| VOI and Kelly contrasts (§4, §5) | `b5b37a1` | `secondary/contrasts.yaml` | 6 `secondary` |
| P4, exploratory (§6, D-008) | `41733c3` | `a474033`: `experiments/phase6/p4_e.yaml` | 3 `exploratory` + 4 `reported` |

Every row was written before the output was printed or read. The holdout was not read.

**Common setting:** the primary configuration (γ = 5, a = €100, H = 120, F = €1, F_plan = €0, plan day 2, S1, tax on, M5, P3 δ = 0.25), with one thing changed per scenario. Root seed 20261127, B = 100, M = 100, M₀ = 1,000 (H = 24: M₀ = 500). Bands are **pointwise nominal 95% percentile-t**, except where stated.

**Validity:**
- No scenario has a zero-wealth path, at the point estimate or in any replicate (after the D-011 fix for `f0`).
- MC s.e. / σ̂ ≤ 0.14 at γ = 5 and H ≥ 60, except kelly (≤ 0.18). It is higher at γ = 10 (≤ 0.22) and H = 24 (≤ 0.27), where σ̂ is small.
- **R0 check (§2):** R0's CEs agree with the confirmatory point estimates within 1.93 combined MC s.e. at all 40 (policy, C₀) cells. The largest gaps are P1 at small C₀ (about −1.9 s.e.).

**How to read this note (§1, multiplicity).** There are about 720 nominal intervals (22 scenarios × 3 comparisons × 10 C₀, plus 60 in the contrasts), strongly dependent: all H ≤ 141 scenarios share month paths (Lemma 3), and neighbouring C₀ are almost collinear. **No single exclusion of 0 is a finding.** Only patterns across scenarios and C₀ are read, and agreement across scenarios is weaker evidence than it looks, because they are not independent replications.

## 1. The scenario table

Δ̂ at C₀ = 50 / 1,000 / 10,000 / 50,000 (EUR CE). "excl." counts the grid points (of 10) whose nominal band excludes 0, with its sign.

| id | P2 − P0 | P3 − P0 | P3 − P1 | P3 − P1 excl. |
|---|---|---|---|---|
| R0 | −769 / −873 / −2,543 / −12,890 | −814 / −1,038 / −3,271 / −13,223 | 7,219 / 8,278 / 17,733 / 58,289 | 10 (+) |
| g2 (γ = 2) | −1,015 / −1,072 / −2,156 / −9,880 | −1,132 / −1,334 / −4,774 / −20,413 | 6,945 / 8,174 / 18,069 / 60,250 | 0 |
| g10 (γ = 10) | −193 / −164 / −712 / −5,274 | −205 / −218 / −795 / −2,967 | 7,115 / 8,131 / 16,642 / 53,617 | 10 (+) |
| a50 | −408 / −526 / −2,535 / −13,527 | −434 / −663 / −3,086 / −13,739 | 4,391 / 5,449 / 14,685 / 54,633 | 10 (+) |
| a250 | −1,834 / −1,957 / −3,124 / −12,059 | −1,950 / −2,155 / −4,040 / −14,574 | 15,698 / 16,774 / 26,612 / 66,456 | 10 (+) |
| h24 | −70 / −100 / −419 / −1,906 | −78 / −126 / −577 / −2,483 | 379 / 484 / 1,482 / 5,925 | 10 (+) |
| h60 | −258 / −326 / −1,056 / −4,848 | −270 / −385 / −1,321 / −5,804 | 1,672 / 2,007 / 5,205 / 18,910 | 10 (+) |
| h240 | −788 / −703 / −7,069 / −68,470 | −1,979 / −2,390 / −15,817 / −96,350 | 44,806 / 49,864 / 85,799 / 212,497 | 0 |
| f0 (F = €0) | −731 / −833 / −2,478 / −12,910 | −774 / −986 / −3,191 / −13,271 | 5,814 / 6,879 / 16,283 / 56,713 | 10 (+) |
| f2 (F = €2) | −804 / −915 / −2,596 / −12,966 | −854 / −1,089 / −3,311 / −13,288 | 8,686 / 9,727 / 19,242 / 59,869 | 10 (+) |
| fplan1 | −734 / −854 / −2,523 / −12,912 | −808 / −1,008 / −3,241 / −13,474 | 6,936 / 8,024 / 17,519 / 57,841 | 10 (+) |
| day16 | −722 / −837 / −2,536 / −12,897 | −773 / −1,004 / −3,267 / −13,786 | 7,180 / 8,236 / 17,673 / 57,671 | 10 (+) |
| s0 | −740 / −839 / −2,501 / −12,754 | −784 / −999 / −3,208 / −12,889 | 6,087 / 6,929 / 14,354 / 46,230 | 10 (+) |
| s2 | −799 / −905 / −2,628 / −13,142 | −845 / −1,078 / −3,390 / −14,269 | 8,248 / 9,495 / 20,708 / 68,259 | 10 (+) |
| s3 | −749 / −850 / −2,464 / −12,818 | −794 / −1,011 / −3,150 / −13,219 | 6,648 / 7,601 / 16,072 / 52,097 | 10 (+) |
| taxoff | −871 / −984 / −3,148 / −17,791 | −918 / −1,177 / −3,635 / −15,766 | 8,490 / 9,762 / 21,265 / 70,102 | 10 (+) |
| o1b, o2b, o3b, tmoff | equal to R0 to within €30 | equal to R0 to within €35 | equal to R0 to within €170 | 10 (+) |
| voi (M0) | −1,808 / −2,182 / −5,166 / −16,220 | −1,808 / −2,178 / −5,211 / −18,096 | 4,355 / 4,772 / 8,683 / 25,131 | 5 (+), C₀ ≤ 1,000 |
| kelly (w*₁) | −1,276 / −1,443 / −7,006 / −51,837 | −1,314 / −1,573 / −5,036 / −23,898 | 6,940 / 8,101 / 17,840 / 57,077 | 2 (+), C₀ = 100, 250 |

**P2 − P0 and P3 − P0:** no band excludes 0 in any scenario at any C₀, with one exception: h24, P3 − P0, pointwise at C₀ = 50 and 100 (upper ends −2.7 and −1.2); its sup-t band contains 0 (§3).

## 2. Patterns

**(i) The sign of H4 does not depend on the configuration.** Δ̂(P2 − P0) and Δ̂(P3 − P0) are negative at every C₀ in all 22 scenarios. The bands contain 0 throughout, so this is a pattern in point estimates, not a rejection.
- The gap shrinks with γ: at C₀ = 1,000 it is −1,072 / −873 / −164 for γ = 2 / 5 / 10. Higher risk aversion pulls the ML targets towards P0's risk-based weights (*interpretation, not tested*).
- It is insensitive to all fee, spread, plan-day and tax-reading changes, which move it by under €100 at C₀ ≤ 1,000.
- As a share of the amount paid it grows with H at large C₀: P2 − P0 at €50k is −8.7% (H = 60), −20.8% (H = 120) and −92.5% (H = 240).

**(ii) The H5 sign is robust, and its size moves with the frictions as the fee hypothesis predicts.** P3 − P1 > 0 at every C₀ in every scenario. Its nominal band excludes 0 everywhere, except g2, h240, kelly (mostly) and voi above €1,000. In those four cases the band is wider (h240, g2, kelly) or the effect is smaller (voi).
- **Fees (CRN contrast with R0, same paths):** at C₀ = 1,000, P3 − P1 is 6,879 (F = €0), 8,278 (F = €1) and 9,727 (F = €2). That is about +€1,400 per euro of fee, almost all from P1's CE (16,085 / 14,631 / 13,127), while P3 moves by under €100.
- **Spreads:** 6,929 (S0), 7,601 (S3), 8,278 (S1), 9,495 (S2), in the order of the industry half-spread (0, 5.0, 10.3, 20.5 bp).
- **The fee hypothesis for H5** (*Empirical hypothesis*, confirmatory note) is **consistent with this, not tested by it.** Even at F = 0, or at S0 (each changed alone), P3 − P1 stays near €6.9k at C₀ = 1,000. So fees and spreads account for only part of the gap; the rest (taxes, turnover, P1's naive rebalancing) is for the §8 decomposition in h4.

**(iii) Tax details hardly matter at this scale.**
- Flipping any one two-month reading (o1b–o3b), or switching the rule off (tmoff), changes no CE by more than €140. The two-month rule needs a loss sale followed by a repurchase within two months; at these sizes, those events are rare or small (*interpretation*).
- Tax off raises the CE of P0, P2 and P3 by about 8–13% and of P1 by 3–7%, and every Δ̂ keeps its R0 sign.

**(iv) The contribution size scales the CEs, not the ranking.** At C₀ = 1,000, a = €50 / €100 / €250 gives P0 ≈ €13k / €24k / €55k, and the order P0 > P2 > P3 > P1 holds at every C₀ in all three.

## 3. H = 24 (D-009): sup-t bands, secondary and conservative

| comparison (level) | crit. | Δ̂ at 50 / 1,000 / 50,000 | simultaneous band at 50 / 1,000 / 50,000 | reading |
|---|---:|---|---|---|
| P2 − P0 (1 − 0.05/2) | 2.35 | −70 / −100 / −1,906 | [−172, 31] / [−283, 84] / [−5,986, 2,174] | contains 0 at every C₀ |
| P3 − P0 (1 − 0.05/2) | 2.50 | −78 / −126 / −2,483 | [−185, 28] / [−320, 69] / [−6,968, 2,001] | contains 0 at every C₀ |
| P3 − P1 (0.95) | 2.35 | 379 / 484 / 5,925 | [273, 485] / [297, 670] / [1,538, 10,312] | **above 0 at every C₀** |

- This is the one setting where the band's validity was studied (coverage 1.00 at H = 24, `coverage_diagnosis.md` §10). Even there, the H4 comparisons cannot be distinguished from 0, while P3 − P1 is above 0 over the whole grid.
- **Transport assumption (unverified):** the coverage study covered P2 vs P0 at 3 grid points in a synthetic world. Applying it to 10 grid points, the P3 comparisons and 𝓔 is an extrapolation.
- Over 24 months the effects are small in euros (P3 − P1 ≈ 11–16% of the amount paid).

## 4. Value of information and the Kelly benchmark (contrasts on common paths)

**VOI, Δ^ML_j = CE(P_j; M5) − CE(P_j; M0)**, at C₀ = 50 / 1,000 / 10,000 / 50,000, with the nominal band at 1,000:

| policy | Δ̂^ML | band at C₀ = 1,000 | bands excluding 0 |
|---|---|---|---|
| P1 | −1,870 / −2,366 / −7,110 / −28,285 | [−5,744, 1,013] | none |
| P2 | 1,039 / 1,309 / 2,623 / 3,330 | [−3,374, 5,992] | none |
| P3 | 995 / 1,140 / 1,941 / 4,873 | [−3,055, 5,336] | none |

- **For the target-tracking policies P2 and P3, the M5 forecasts add a positive point value** (about €1–1.3k at C₀ ≤ 1,000, which is 8–10% of the amount paid). The bands contain 0; their half-width is about 3.5 times the point value.
- **For P1 the point value is negative.** With full monthly rebalancing, more informative targets mean more trading, and more fees. That is consistent with Proposition 3 not applying to fixed rules (`policies.md` §7); it is not a contradiction.
- So, at the point estimates: the ML signal is worth something *inside* P2 and P3, yet both still fall short of P0. **The shortfall of P2/P3 against P0 is mostly not the signal's fault** (P2 − P0 under M0 is about −2,200, under M5 about −870, at C₀ = 1,000). It comes from the risk-based tilt away from P0's weights, net of costs. This is an *interpretation* of point estimates whose bands contain 0.

**Kelly (w*_{γ=1} targets, CE at γ = 5), minus R0:** −221 to −9,463 (P1), −507 to −38,947 (P2), −493 to −10,675 (P3) across the grid. Every point estimate is negative, and every band contains 0. The more aggressive targets lose CE for a γ = 5 investor, mostly at large C₀, as expected. This is a benchmark, not a candidate policy.

## 5. P4, exploratory (D-008)

Root seed 20261128. Gate branch: full (projected 33.9 h); B = M = 20, M₀ = 100. Policies: P0, P1, P2, P4 on common paths; C₀ ∈ {1k, 10k, 50k}. Bands: Δ̂ ± 1.96 σ̂, **nominal, normal approximation, B = 20**.

| C₀ | CE P0 / P1 / P2 / P4 | P4 − P0 | P4 − P1 | P4 − P2 |
|---:|---|---|---|---|
| 1,000 | 22,613 / 13,970 / 22,311 / 22,168 | −445 [−5,761, 4,871] | 8,198 [2,187, 14,209] | −143 [−3,831, 3,545] |
| 10,000 | 45,931 / 26,145 / 45,097 / 42,044 | −3,887 [−20,163, 12,389] | 15,899 [968, 30,829] | −3,054 [−14,568, 8,461] |
| 50,000 | 146,725 / 79,037 / 141,536 / 123,741 | −22,984 [−86,325, 40,356] | 44,704 [−15,163, 104,572] | −17,795 [−69,844, 34,255] |

- **Solve quality:** 180,000 MIQP solves, 0 fallbacks to P2, and 3.6% / 4.1% / 6.5% time-limited at the three C₀.
  - The absolute gap has median about 10⁻⁸ and maximum 0.06.
  - The relative gap reaches several hundred only where the objective is near 0.
  - Because of the time-limited solves, P4 is reproducible only up to CPU speed and load (§6). No zero-wealth paths.
- **Reading:** at the point estimates, P4 is close to P2 at €1k and falls behind P2 and P0 as C₀ grows. It beats P1: by about as much as P3 does at €1k (8,198 vs 8,278 in R0), and by less at €10k and €50k. With B = 20 and nominal bands, nothing here goes beyond exploration.
- The MIQP's fixed-cost-aware trading shows no CE advantage over the much simpler band rule or the plain plan.

## 6. What this does and does not justify

**It justifies:**
- **The sign of the confirmatory point estimates is not an artifact of the primary configuration.** P2 and P3 fall short of P0, and P3 beats P1, across 22 one-at-a-time changes: γ, a, H, fees, spreads, plan day, tax switches, forecast model and targets.
- **At H = 24**, the one horizon with a validated band, P3 − P1 > 0 holds simultaneously over the grid, and the H4 comparisons are indistinguishable from 0. This is secondary and conservative.
- **The size of P3 − P1 rises with the fee and the spread**, on common paths. That is consistent with costs driving part of H5.
- **Tax-rule details are second order** for these policies and amounts (two-month readings, the rule itself).

**It does not justify:**
- **Any single secondary exclusion as a finding.** That includes the h24 pointwise P3 − P0 exclusions at C₀ = 50 and 100, and the voi and kelly partial exclusions.
- **"The ML signal has value."** The VOI point estimates for P2 and P3 are positive, but every band contains 0, at this budget, and it is a secondary.
- **"The ML signal has no value."** Same bands.
- **"Fees cause H5."** The fee and spread scenarios show co-movement on common paths, not a decomposition, and a large gap remains at F = 0 and S0. The decomposition is h4.
- **Anything from h240 or h60 bands.** h240 is beyond any studied H/T (bias expected to be large, §9.2 option a), and h60 is not validated.
- **Equivalence** of any pair of policies.
- **P4 vs anything.** It is exploratory, with B = 20 and nominal bands.
- **Anything about the holdout**, or about configurations outside the registered grid.
