# Phase 6(h3d): variance reduction from common random numbers (secondary_runs.md §8)

Run `f2516c9` on the 501 confirmatory job files (sha `684c93813c0d659e`), with no new simulation. One `diagnostic` row per comparison was written to `experiments/log.csv` before the output was read. Output: `experiments/phase6/crn_diagnostic.yaml`.

**ρ = v_ind / v_CRN** is the factor by which the Monte Carlo variance of Δ̂ would grow if the two policies ran on independent path sets of the same size (Proposition 4).

| comparison | ρ, delta method, M₀ = 2,000 | ρ, median over 500 replicates (M = 200) | ρ, empirical (20 sets × 100), range of 95% intervals | band width without CRN |
|---|---|---|---|---|
| P2 − P0 | 6.0 (C₀ ≤ 1k) → 2.4 (50k) | 6.1 → 2.2 | 2.9–4.6, intervals ⊂ [1.1, 9.1] | ×1.046–1.051 |
| P3 − P0 | 5.9 → 3.6 | 6.3 → 3.2 | 4.4–7.3, intervals ⊂ [2.2, 21.7] | ×1.049–1.055 |
| P3 − P1 | 4.1 → 3.4–3.8 | 3.6 → 2.2 | 3.9–5.3, intervals ⊂ [1.6, 14.8] | ×1.018–1.021 |

**Readings:**
- **CRN reduces the Monte Carlo variance of Δ̂ by a factor of about 2–6.** The factor is largest at small C₀ and falls as C₀ grows, plausibly because at small C₀ both policies' wealth is dominated by the same contributions (an interpretation, not tested).
  - The empirical estimates are noisy (20 sets), but every one of their 95% intervals contains the delta-method value at the same C₀, so the two methods agree.
- **For the point estimates this matters:** without CRN, the MC s.e. of each Δ̂ would have been √ρ ≈ 1.5–2.5 times larger. The confirmatory MC s.e. was 3–9% of σ̂, so it would have been about 5–20%.
- **For the bands it hardly matters:** without CRN they would have been only 2–5% wider (*approximation*: law of total variance, with inner variances from the delta method).
  - The reason: at M = 200, Monte Carlo noise is a small share of the replicate variance σ̂². Solving (band ratio)² − 1 = (ρ − 1)·v_CRN/σ̂² gives a CRN-inner share of about 2–2.5% for P2 − P0 and P3 − P0, and about 1.5% for P3 − P1.
  - So the width of the confirmatory bands is sampling uncertainty from the 141-month history, not simulation noise.

**What this does and does not justify:**
- **It justifies:** CRN worked as designed in the confirmatory run, and the reported bands are not inflated by inner MC noise to any material degree.
- **It does not justify:**
  - Any statement about the *validity* of the bands. Their known conservatism at H = 120 (`coverage_diagnosis.md` §6, §8) comes from the outer bootstrap's over-dispersion and the bias of the point estimate, which this diagnostic does not touch.
  - Transport to the secondary budget M = 100, where the inner share roughly doubles (to about 3–5% of σ̂²), still small. This is an approximation by 1/M scaling.
  - Agreement with the synthetic world. There, at H = 120, the inner share at M = 100 was about 6% / 17% / 70% at C₀ = 100 / 2,500 / 50,000 (`coverage_diagnosis.md` §10). On 𝓔 it is far smaller at large C₀, so that synthetic world overstates the MC noise at €50k for these data.
