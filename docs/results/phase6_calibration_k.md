# Phase 6(g): calibration on 𝒦 (evaluation.md §6.1)

Run `18b0625`, root seed 20261125. The setting is the primary configuration: γ = 5, a = 100, H = 120, F = 1, F_plan = 0, S1 industry half-spread 10.25 bp, tax on, M5, C0 = 1,000.

- **Block length on 𝒦:** 2. The Politis–White estimates are 1.95 for the market and 1.42 for the active return; the np variant gives the same values.
- **Validity:** none of the 3,740 jobs has W ≤ 0, and there are no constraint violations.
- **Outputs:** `experiments/phase6/calibration.yaml`, `calibration_jobs.jsonl`, and 19 `calibration` rows in `experiments/log.csv`, logged before inspection.

## P3 (M_K = 500 common paths)

| δ | CE | s.e. | gap to best | paired s.e. |
|---|---:|---:|---:|---:|
| 0.005 | 11,597 | 218 | 5,402 | 246 |
| 0.01 | 11,681 | 221 | 5,319 | 245 |
| 0.02 | 11,855 | 218 | 5,144 | 239 |
| 0.05 | 12,738 | 237 | 4,262 | 218 |
| 0.10 | 15,140 | 278 | 1,859 | 134 |
| **0.25** | **16,999** | 351 | 0 | — |
| P2 (reference, δ → ∞) | 17,083 | 351 | | |

**Selection under the rule:** δ̂ = 0.25. It is the unique argmax, and the tie set is {0.25}.

**Reading (descriptive, calibration data only):**
- CE increases monotonically in δ, and the selected value sits at the upper edge of the pre-specified grid.
- On the same paths, the paired difference P3(0.25) − P2 is −84 (paired s.e. 39). The two policies give identical terminal wealth on 30% of the paths.
- So on 𝒦 at C0 = 1,000, the no-trade band adds nothing over P2, and the best P3 is close to its P2 limit.
- The rule was applied as pre-specified. The grid is **not** extended after seeing this, because that would be tuning on the result.

## P4 (20 common paths, exploratory per D-008)

**Selection under the rule:**
- The argmax is (K = 5, P_min = 0, no-rebuy on), with CE 17,185 (s.e. 1,167).
- The tie set is {(5,0,off), (5,0,on), (10,0,off), (10,0,on), (10,100,off)}.
- The least-trading member is **(K = 5, P_min = 0, no-rebuy on)**, which is also the argmax.

With 20 paths the paired s.e. of the gaps is 700–1,700, so the ranking is weak.

**Solve quality (D-008):**
- **P_min = 0, K ∈ {5, 10}:** 14–18% of solves hit the 20-s time limit, with 0 fallbacks. The median relative gap is about 0 and the 90th percentile is 12–16%.
- **P_min = 100:** 69–90% of solves are time-limited, and the 90th-percentile relative gap is above 100%.
- **K = 49, P_min = 0:** 256 and 103 fallbacks to P2 out of 2,400 solves.

**Approximation:** the relative gap is |obj − bound| / |obj|. It inflates when the objective is near 0, so the maximum values (up to about 700) say more about that denominator than about solution quality.

## What this does and does not justify

**It justifies:**
- freezing δ̂ = 0.25 and (5, 0, on) for the 𝓔 runs.

**It does not justify:**
- any claim that P3 or P4 beats P2 or P0. These are in-sample calibration values on 𝒦, at a single C0, and selected by maximization.
- reading the P4 ranking as precise.
- concluding that wider bands would help or hurt beyond the grid.
