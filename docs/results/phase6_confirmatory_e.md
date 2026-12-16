# Phase 6(h2): confirmatory run on 𝓔 (evaluation.md §6.3; H4 and H5 under D-008)

Run `1ff6252`, outputs `8290c59`. Root seed 20261120, B = 500 outer replicates of M = 200 inner paths, M₀ = 2,000 point-estimate paths, block length 2 (frozen on 𝒦).

**Setting:** the primary configuration, which is:
- γ = 5, a = €100/month, H = 120 months;
- F = €1, F_plan = €0;
- S1 half-spreads (P0 1.86 bp, industries 10.25 bp; §6.2);
- tax on, model M5;
- P3 δ = 0.25 (frozen).

Sample block: 𝓔 = 2012-01..2023-09. The holdout is untouched.

**Validity:**
- All 501 jobs are complete, with no constraint violations.
- No path has W ≤ 0, at the point estimate or in any replicate, so Lemma 1 never applies.
- The MC s.e. of each Δ̂ is 3–9% of σ̂, so M₀ is large enough (§6.3).

**Outputs:** `experiments/phase6/confirmatory.yaml` and `confirmatory_ce.parquet`. There are 3 `confirmatory` rows and 4 `reported` rows in `experiments/log.csv`; they were written before anything was printed or inspected.

**History of the run (D-010):**
- The first launch at `3138d87` wrote no output: a FIFO rounding bug made one job fail, and the pool then drained its queue without saving anything.
- This is its fixed relaunch, with the same seeds and protocol.
- No result of the failed launch exists, so there is only one result to report.

All amounts are EUR certainty equivalents of after-tax terminal wealth at γ = 5. "Paid" means C₀ + H·a = C₀ + 12,000.

## Certainty equivalents (point estimate, MC s.e.)

| C₀ | P0 | P1 | P2 | P3 |
|---:|---:|---:|---:|---:|
| 50 | 21,413 (135) | 13,514 (82) | 20,525 (114) | 20,473 (113) |
| 100 | 21,555 (136) | 13,589 (83) | 20,655 (115) | 20,601 (114) |
| 250 | 21,979 (140) | 13,814 (85) | 21,050 (119) | 20,984 (117) |
| 500 | 22,683 (147) | 14,189 (88) | 21,727 (125) | 21,620 (123) |
| 1,000 | 24,081 (161) | 14,933 (95) | 23,064 (138) | 22,898 (134) |
| 2,500 | 28,213 (204) | 17,134 (117) | 26,982 (179) | 26,689 (167) |
| 5,000 | 34,972 (279) | 20,732 (158) | 33,244 (254) | 32,874 (235) |
| 10,000 | 48,232 (434) | 27,781 (252) | 45,422 (417) | 44,696 (386) |
| 25,000 | 87,364 (912) | 48,429 (606) | 80,676 (1,008) | 79,238 (907) |
| 50,000 | 151,774 (1,709) | 82,278 (1,307) | 138,184 (2,153) | 137,007 (2,002) |

## H4: active ML-target policies vs the passive plan P0 (headline, prereg §6)

Each comparison uses a simultaneous sup-t band at 1 − 0.05/2 over the 10-point grid.

**P2 − P0** (critical value 2.63):

| C₀ | Δ̂ | σ̂ | simultaneous band | rejects | Δ̂ / paid | MC s.e. |
|---:|---:|---:|---|---|---:|---:|
| 50 | −888 | 1,864 | [−5,783, 4,006] | no | −7.4% | 72 |
| 100 | −900 | 1,886 | [−5,853, 4,052] | no | −7.4% | 73 |
| 250 | −929 | 1,953 | [−6,056, 4,199] | no | −7.6% | 75 |
| 500 | −956 | 2,062 | [−6,369, 4,458] | no | −7.6% | 79 |
| 1,000 | −1,017 | 2,277 | [−6,995, 4,960] | no | −7.8% | 87 |
| 2,500 | −1,231 | 2,897 | [−8,837, 6,375] | no | −8.5% | 116 |
| 5,000 | −1,728 | 3,892 | [−11,948, 8,491] | no | −10.2% | 174 |
| 10,000 | −2,810 | 5,809 | [−18,063, 12,443] | no | −12.8% | 306 |
| 25,000 | −6,688 | 11,499 | [−36,880, 23,505] | no | −18.1% | 801 |
| 50,000 | −13,590 | 20,780 | [−68,152, 40,972] | no | −21.9% | 1,781 |

Crossings of 0 along the grid: 0 in 79% of replicates, 1 in 18.4%, 2 or more in 2.6%.

**P3 − P0** (critical value 2.57):

| C₀ | Δ̂ | σ̂ | simultaneous band | rejects | Δ̂ / paid | MC s.e. |
|---:|---:|---:|---|---|---:|---:|
| 50 | −940 | 1,828 | [−5,644, 3,764] | no | −7.8% | 72 |
| 100 | −954 | 1,851 | [−5,719, 3,810] | no | −7.9% | 73 |
| 250 | −995 | 1,912 | [−5,917, 3,928] | no | −8.1% | 75 |
| 500 | −1,063 | 2,016 | [−6,251, 4,126] | no | −8.5% | 79 |
| 1,000 | −1,183 | 2,218 | [−6,893, 4,526] | no | −9.1% | 87 |
| 2,500 | −1,524 | 2,807 | [−8,749, 5,701] | no | −10.5% | 113 |
| 5,000 | −2,099 | 3,775 | [−11,815, 7,618] | no | −12.3% | 157 |
| 10,000 | −3,536 | 5,679 | [−18,153, 11,081] | no | −16.1% | 263 |
| 25,000 | −8,126 | 11,412 | [−37,498, 21,246] | no | −22.0% | 620 |
| 50,000 | −14,768 | 20,515 | [−67,569, 38,034] | no | −23.8% | 1,388 |

Crossings of 0 along the grid: 0 in 81% of replicates, 1 in 16.2%, 2 or more in 2.8%.

**Result (fixed reading, §6.3):** H4 is **not rejected at any C₀**, for either policy.
- The break-even sets are as wide as they can be: the inner set {ℓ ≥ 0} is empty and the outer set {u ≥ 0} is the whole grid. So the data can locate no C₀ at which the active policies beat P0, and none at which they lose to it.
- Both point estimates are negative at every C₀. They fall from about −7.5% of the amount paid at C₀ = 50 to about −22% at €50k.
- The bands are 4–5 times wider than |Δ̂|. This is not evidence of equivalence: no equivalence margin was registered, and the bands are wide enough to contain economically large differences of either sign.

## H5: the no-trade band P3 vs naive rebalancing P1 (prereg §6)

Simultaneous sup-t band at 0.95 over the grid (critical value 2.48):

| C₀ | Δ̂ | σ̂ | simultaneous band | rejects | Δ̂ / paid | MC s.e. |
|---:|---:|---:|---|---|---:|---:|
| 50 | 6,959 | 2,233 | [1,412, 12,506] | **Δ > 0** | 57.8% | 69 |
| 100 | 7,012 | 2,259 | [1,400, 12,623] | **Δ > 0** | 57.9% | 70 |
| 250 | 7,170 | 2,332 | [1,377, 12,963] | **Δ > 0** | 58.5% | 72 |
| 500 | 7,431 | 2,458 | [1,324, 13,539] | **Δ > 0** | 59.5% | 75 |
| 1,000 | 7,965 | 2,700 | [1,256, 14,674] | **Δ > 0** | 61.3% | 82 |
| 2,500 | 9,556 | 3,397 | [1,117, 17,994] | **Δ > 0** | 65.9% | 105 |
| 5,000 | 12,142 | 4,512 | [933, 23,351] | **Δ > 0** | 71.4% | 147 |
| 10,000 | 16,914 | 6,657 | [377, 33,452] | **Δ > 0** | 76.9% | 248 |
| 25,000 | 30,808 | 13,018 | [−1,533, 63,150] | no | 83.3% | 563 |
| 50,000 | 54,729 | 23,470 | [−3,577, 113,035] | no | 88.3% | 1,220 |

Crossings of 0 along the grid: none, in all 500 replicates.

**Result (fixed reading, §6.3):** H5 is **rejected in favour of Δ > 0 for C₀ ≤ 10,000**, which is 8 of the 10 grid points, at simultaneous level 0.95.
- The inner break-even set is {50, …, 10,000}.
- At 25k and 50k the band contains 0, so H5 is not rejected there.

## Sensitivity: bias of the point estimate at H = 120 (Approximation, not a correction)

The coverage diagnosis (`coverage_diagnosis.md` §6 and §8, synthetic world, H/T = 0.85) found:
- at H = 120 the band is valid but conservative (coverage 1.00);
- Δ̂ is biased upward by about 1.1 s, where s is the true sampling sd;
- s ≈ σ̂/2.5, so the bias is about **0.44 σ̂**.

*Approximation (unverified transport):* suppose the same relative bias holds on 𝓔, and shift each band down by 0.44 σ̂.
- **H5:** the lower end stays positive for C₀ ≤ 1,000, at 430 / 407 / 350 / 242 / 68, and turns negative from 2,500 on.
- **H4:** the bands stay non-rejecting.

This is a reading aid, not a recalibration. The diagnosis does not license shrinking or shifting the band (`coverage_diagnosis.md` §6), and the bias was measured in a synthetic world for P2 vs P0 only (not P3 vs P1). The confirmatory result is the registered band above.

## What this does and does not justify

**It justifies:**
- **H4:** at the registered level, this design cannot detect a CE difference between the ML-target policies (P2, P3) and the passive savings plan at any C₀ in the grid. The point estimates favour P0 throughout.
- **H5:** under these frictions, the no-trade band P3 gives a higher CE than naive monthly rebalancing P1 at every C₀ up to €10,000, simultaneously over that range. The size of the effect is uncertain: the band's lower end is €377–1,412, against point estimates of €7–17k. The sensitivity above suggests the rejection is most robust at C₀ ≤ €1,000.

**It does not justify:**
- **"The ML signal has no value":** H4 is a non-rejection, and the band is known to be conservative at H = 120. Value of information (VOI) and the H = 24 secondary (D-009) are still to come.
- **"P0 beats P2/P3":** no band lies below 0.
- **Equivalence of the active policies and P0.**
- **A cause for H5.** *Empirical hypothesis, to be tested by the §8 decomposition (h4):* most of the gap is P1's fees. P1 places up to 49 regular orders a month at €1 each, plus spreads, while P3 trades only when a weight leaves its band.
- **Any comparison of P3 with P2.** It is not in the confirmatory set; the point estimates differ by €50–1,400.
- **Anything about P4**, which is exploratory (D-008) and not yet run on 𝓔.
- **Anything outside the primary configuration** (other spread or plan-fee scenarios, γ, a or H), or **about the holdout**.
