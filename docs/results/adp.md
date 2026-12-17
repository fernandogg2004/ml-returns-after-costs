# Robust targets and an approximate dynamic programming policy (P5) — results

> Spec: `docs/math/adp.md` (approved 2026-12-16; §5.2 amended by deviation D-015). Outputs: `experiments/adp/`. Log rows, phase "A": descriptive `9d3dc8530c68`; simulation `058393f055c9`, `34921ae57676`; calibration `f4ab903b3155` to `9695104f76fe` (6 rows); exploratory `84b781a81b18`, `1d1a53399bc9`, `1a8912ab3fe3`, `5ebeef3d268d`; descriptive `2df31a61add7` to `b17c950e55eb` (6 rows).
>
> **Evidence status: exploratory.** 𝓔 was already used for H4 and H5. 𝓗 was not touched. The four comparisons carry no correction across them.

## 1. Summary

- **Robust target (κ = 1).** No certainty-equivalent (CE) difference can be detected against the mean–variance (MV) target, for P2 or P3, at any starting capital.
- **P5.** Calibration on 𝒦 preferred P2 to every version of P5, clearly. The best version, $h=1$, was still run on 𝓔 as the spec requires, labelled **not selected**. There its point estimates are 10% to 26% below P2 and P3, but every band contains zero: **inconclusive**.
- All 40 bands (4 comparisons × 10 starting amounts) contain zero.

## 2. Checks before the run

V1–V7 all pass. Three results matter for reading what follows.

**κ = 1 looks too cautious (V3, simulated truth).** Gain in true monthly utility over κ = 0, in basis points. ν is the share of noise in the forecast (0 = perfect, 1 = pure noise); simulation s.e. at most 0.7.

| ν | κ = 0.25 | κ = 0.5 | κ = 1 | Equal weight |
|---|---|---|---|---|
| 0 | −4.2 | −11.9 | −29.8 | −63.0 |
| 0.5 | −2.2 | −7.9 | −22.0 | −50.9 |
| 0.8 | +1.3 | −1.1 | −9.6 | −30.8 |
| 0.9 | +2.7 | +1.5 | −4.5 | −21.8 |
| 1 | +3.8 | +4.1 | +1.0 | −13.1 |

In this simulated world κ = 1 helps only when the forecast is pure noise, and smaller values do better. κ = 1 had been fixed in advance and was kept.

**P5's idea works on a small problem with a known solution (V6).** Two assets, no tax, 4 periods. P5 loses 9–11 bp of CE on average against the exact optimum, at all four wealth levels, and its no-trade region is close to the exact one. P2 loses 60–270 bp. This tests the idea, not the production code, and the forecasts there are correct by construction.

**Calibration chose P2 (𝒦, $C_0=1{,}000$, 500 paths).**

| $h$ (months) | CE | Minus P2 (paired s.e.) | Months with a band trade, of 143 |
|---|---|---|---|
| 0 (= P2) | 17,083 | — | 0 |
| 1 | 14,179 | −2,903 (175) | 49 |
| 3 | 12,994 | −4,089 (216) | 92 |
| 6 | 12,548 | −4,535 (228) | 102 |
| 12 | 12,732 | −4,351 (217) | 103 |
| 24 | 13,077 | −4,006 (206) | 98 |

On 500 fresh paths $h=1$ is again below P2: −2,608 (251). These standard errors cover simulation noise only, not the fact that 𝒦 is a single history.

## 3. Robust target on 𝓔

ΔCE in euros after 10 years, γ = 5, €100 a month, scenario S1. Brackets are 95% sup-t bands, simultaneous over the ten starting amounts within each comparison. P0 matches the stored Phase 6 jobs exactly, which confirms that the paths are paired.

| Start | P2: robust − MV | P3: robust − MV |
|---|---|---|
| €50 | −580 [−2,707, 1,547] | −522 [−2,498, 1,453] |
| €1,000 | −792 [−3,430, 1,846] | −621 [−3,008, 1,766] |
| €10,000 | −716 [−8,139, 6,707] | +40 [−6,925, 7,005] |
| €50,000 | +4,761 [−26,303, 35,826] | +6,081 [−22,154, 34,315] |

- **Size.** The point estimates run from −3.5% to +4.4% of the MV version's CE: negative for small starts and positive for large ones.
- **Against equal weight (descriptive).** Robust P2 and P3 have a lower CE than the equal-weight control at the six starts up to €2,500 (by €31–123), and a higher one at the four from €5,000 (by €92–3,218). There is no consistent gain over ignoring the forecast, which is what spec §9 requires before crediting it.
- **Other radii (descriptive).** κ = 0.5 and κ = 2 show the same pattern against MV: below it for small starts, above it at €50,000.
- **Precision.** At €1,000 the half-widths are €2,638 and €2,387, narrower than the €3,400–4,100 expected in the spec, but still 18–20% of the €13,000 paid in.

## 4. P5 on 𝓔 ($h=1$, not selected)

| Start | P5 − P3 | P5 − P2 | Months with a P5 trade |
|---|---|---|---|
| €50 | −2,155 [−5,419, 1,108] | −2,207 [−5,546, 1,131] | 31% |
| €1,000 | −2,372 [−6,593, 1,850] | −2,537 [−6,836, 1,761] | 34% |
| €10,000 | −7,994 [−20,595, 4,606] | −8,720 [−21,798, 4,358] | 44% |
| €50,000 | −34,890 [−83,919, 14,139] | −36,067 [−89,284, 17,149] | 47% |

- **Direction.** All 20 point estimates are negative, −10% to −26% of the reference CE, in the same direction as on 𝒦. The 20 share one return history, so their common sign is not independent evidence.
- **Precision.** The spec said the bands would be narrow (about €570 at €1,000) only if P5 behaved like P3. It does not: it trades in a third to a half of the months, and the half-width is €4,221.
- **Why it might lose (hypothesis, not tested).** P5 scores each trade with the forecast taken at face value. On the toy problem, where the forecast is right, the same idea works. With a forecast IC near 0.02, the benefit it expects may mostly not arrive, while costs and taxes always do.

## 5. The realized path 2012-01 … 2023-09 (descriptive)

One path of 141 months. Terminal wealth in euros.

| Start | P2 (MV) | P3 (MV) | P5 | P2 (robust) |
|---|---|---|---|---|
| €50 | 25,649 | 24,664 | 22,832 | 25,127 |
| €1,000 | 28,230 | 27,393 | 27,631 | 28,138 |
| €10,000 | 51,590 | 51,590 | 61,009 | 57,593 |
| €50,000 | 157,059 | 161,657 | 183,857 | 180,227 |

- **P5 goes the other way here.** It ends above P2 at the five starts from €2,500, and below it at the five smaller ones. One path cannot settle the comparison, but it does not point the same way as the bootstrap estimates.
- **P5 trades more:** turnover 0.72–1.09, against 0.18–0.33 for P2 and P3.
- **Robust P2 and P3 are identical** at all ten starts, so they are not separate evidence: the robust version of P3 never left its band on this path.

## 6. Provenance

- The run used `6711cfe` (clean), seed 20261120, 500 × 200 paths plus 2,000 point paths, and the frozen configuration `config/experiments/adp_selected.yaml`. It took 20.6 hours.
- The MV versions of P2 and P3 are the Phase 6 confirmatory jobs (SHA-256 `684c93813c0d659e`).
- **Deviation D-015** changed how P5 scores unspent sale proceeds, after a crash and before any P5 result existed.

## 7. What this does and does not justify

**Justifies:**
- On 𝒦, under the fixed rule, no version of P5 improved on putting only the contributions to work (P2).
- On 𝓔, neither the robust target nor P5 ($h=1$) gives a detectable change in certainty equivalent.

**Does not justify:**
- "P5 is worse than P2 or P3." The 𝓔 bands contain zero, and the calibration result describes one history.
- "The robust and MV targets are equivalent." No margin was set, and the bands allow differences of thousands of euros either way.
- "Dynamic programming does not help here." P5 is one simple approximation with one tuned parameter, not the optimal policy.
- "Robust targets do not help." κ = 1 was a choice, and the simulation suggests it was too large. Choosing κ now from these results would be fitting to 𝓔.
- Any confirmatory claim. That would need new data.
