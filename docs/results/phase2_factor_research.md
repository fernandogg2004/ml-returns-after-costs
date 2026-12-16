# Phase 2 results: industry factor research (design R3)

**Run:** `scripts/phase2/run_factor_research.py` at commit `8ca011a` (clean tree), snapshot hash `b0be0249…`, 2026-11-19. Outputs are in `experiments/phase2/*.csv`, and every test is in `experiments/log.csv`.
**Specification:** `docs/math/factor_research.md` and derivations. H1 is two-sided with Holm (D-004).
**Data:** holdout-guarded panel. No holdout access was logged.

---

## 1. Confirmatory: H1 (sample 𝒪 = feature months 2000-01 → 2023-08, T = 284)

Mean monthly Spearman IC of each characteristic against the next-month demeaned return. NW standard errors with L = 5; the fixed-$b$ critical value is 2.006.

| Characteristic | Mean IC | SE | t | p | Holm p | Reject at FWER 5%? | MDE (80% power)¹ |
|---|---:|---:|---:|---:|---:|:-:|---:|
| mom | 0.0279 | 0.0155 | 1.81 | 0.071 | 0.568 | no | 0.055 |
| rev | 0.0070 | 0.0146 | 0.48 | 0.631 | 1.000 | no | 0.052 |
| vol1 | −0.0038 | 0.0172 | −0.22 | 0.825 | 1.000 | no | 0.062 |
| vol12 | 0.0031 | 0.0191 | 0.16 | 0.870 | 1.000 | no | 0.068 |
| beta | 0.0044 | 0.0215 | 0.21 | 0.837 | 1.000 | no | 0.077 |
| bm | 0.0034 | 0.0158 | 0.22 | 0.828 | 1.000 | no | 0.057 |
| size | −0.0187 | 0.0165 | −1.13 | 0.257 | 1.000 | no | 0.059 |
| nfirms | −0.0136 | 0.0133 | −1.03 | 0.304 | 1.000 | no | 0.048 |

¹ MDE = minimum detectable mean IC at 80% power, two-sided, at Holm's first-step level α/8. Computed **after** seeing the results, so it describes this sample's sensitivity; it is not a pre-specified power analysis.

- **Result: H1 is not rejected for any characteristic.**
- The fixed-$b$ decisions agree.
- IC series show negligible persistence (AR(1) coefficients between −0.04 and 0.11), so the NW bias of derivations D4 is not a concern here.

## 2. Exploratory (BY q-values across all 32 exploratory tests)

**Pre-sample 1970–1999** (T = 360; in-sample history, never pooled with 𝒪):
- momentum IC **0.078** (t = 4.77; BY q = 0.0001)
- 1-month return IC **0.073** (t = 5.89; q < 0.0001), i.e. *continuation*, consistent with industry-level evidence (Moskowitz & Grinblatt 1999)
- These two are the only exploratory tests that survive BY. All other pre-sample characteristics are insignificant.

**Within 𝒪, no exploratory test survives BY (all q ≥ 0.40):**
- **Multivariate Fama–MacBeth:** all eight slopes are insignificant after BY. The smallest p is $z_{vol1}$: γ = −0.0029, p = 0.046, q = 0.85. Design condition numbers range from 3.1 to 13.2 (median 5.4), so the designs are well conditioned.
- **Quintile long–short (USD), FF3 alphas:**
  - nominal p < 0.05 for momentum (+0.55%/month, p = 0.043), beta (−0.58%/month, p = 0.009) and nfirms (−0.40%/month, p = 0.025)
  - all have BY q ≥ 0.40
  - the monotonicity test is not rejected for any characteristic
- **IC decay (momentum):** 0.028 at h = 1, falling to about 0 by h = 6–8 and slightly negative at h = 9–12.
- **Ad hoc sub-periods, logged after inspection** (see §4): momentum IC 0.019 (t = 0.80) in 2000–2011 and 0.037 (t = 1.87) in 2012–2023.

## 3. What these results justify, and what they do not

**Justified:**
- Within this pre-registered design, there is **no confirmatory evidence** that any of the 8 industry characteristics predicts next-month cross-sectional industry returns over 2000–2023 at FWER 5%.
- The sample can detect mean ICs of roughly **0.05–0.08** at 80% power. Effects as large as the 1970–1999 momentum and continuation ICs (about 0.075) would probably have been detected if they had persisted.
- Industry-level signals are weak in this period. This sets expectations for Phase 3, where combining weak signals (H1-model) is a pre-registered test.

**Not justified:**
- **"Industry characteristics have no predictive power."** Failure to reject is not evidence of equivalence.
  - The momentum CI, about [−0.002, 0.058], is compatible with zero and with a modest effect.
  - No equivalence margin was registered, so no equivalence claim is made.
- **"Momentum decayed after 1999"** as a tested statement. The 1970–1999 vs. 2000–2023 contrast is exploratory and untested here. It is a plausible decay story (cf. McLean & Pontiff 2016 [M]), not a finding.
- **Any economic conclusion about frictions.** That is Layer C (Phase 5–6). Layer-B alphas are gross of costs, exploratory, and do not survive multiplicity control.
- **Any statement about single stocks or other markets.** This is a 49-industry, US, EUR-converted design.

**Consequences for the plan:** none. The pre-registration fixes the feature set, models and policies independently of these results (firewall, spec §0). Phase 3 proceeds as registered.

## 4. Process notes (disclosed)

1. The momentum sub-period split and the MDE table were computed **ad hoc after** the main run and inspected before being logged. They are now in `experiments/log.csv`, marked "LOGGED AFTER INSPECTION". They are exploratory and do not affect any confirmatory result.
2. **Direction of the monotonicity test.** The MR test direction was set by the sign of the 𝒪 IC (data-dependent). It is acceptable only because MR is exploratory, and none rejected.
3. Alphas use FF3 only. Carhart and FF5 factors were not downloaded.
