# Data-snooping diagnostics: results

> Spec: `docs/math/data_snooping.md` (approved 2026-12-14; size calibration §9, option 1). Outputs: `experiments/snooping/spa.yaml`, `experiments/snooping/pbo.yaml`. **Corrected 2026-12-16 (D-014):** the IC version counted 36 constant months of M4 instead of 84; §1 shows the rerun `15e6415`, which supersedes run `bec94c5` ($p_{SPA_c}$ 0.466, SPA$_c$ size 6.4%, α* 0.039). No conclusion changed. Log rows: runs `bec94c5` and `15e6415` (SPA, 6 rows each) and `719249b` (PBO, 2 rows), phase "S". Diagnostic only: no estimand, decision or frozen choice changes. 𝓔 was not used; 𝓗 (spent) was not used.

## 1. Q-A: does any searched signal beat "no forecast" on 𝒪? (Reality Check, SPA, stepM)

Sample 2000-01 … 2023-08, $T=284$ months; stationary bootstrap, $B=10{,}000$, common mean block from Politis–White.

| Version | Candidates | $p_{RC}$ | $p_{SPA_c}$ | stepM set | Measured size at 5% (RC / SPA$_c$) | Size-adjusted $\alpha^*$ (RC / SPA$_c$) |
|---|---|---|---|---|---|---|
| IC vs 0 | 21 (8 characteristics × 2 signs, M1–M5) | 0.419 | 0.469 | empty | 5.6% / 6.3% | 0.047 / 0.040 |
| MSE vs M0 | 5 (M1–M5) | 0.859 | 1.000 | empty | 3.9% / 4.7% | 0.057 / 0.051 |

- **Size calibration.** The dependence of the real IC series is weak (lag-1 autocorrelations between −0.08 and 0.11), so the over-rejection found at φ = 0.3 in validation (§8 of the spec) does not arise here: the measured size is 5.6–6.3% (95% intervals include 5%) for the IC version and at or below 5% for the loss version.
- **Result.** No rejection, nominal or size-adjusted, in either version. After accounting for the search over 21 signals, the data are compatible with no signal having a positive mean IC on 𝒪; and no model has lower mean squared error than the zero forecast with confidence.
- **Consistency with earlier results.** It agrees with H1 (no characteristic survives Holm; D-004) and with the model-IC results (M3 p_Holm 0.082). The search-adjusted p-value (0.47) is much larger than the best single nominal p-value, which is the point of the correction.

**Does not justify:** "the signals have no predictive value" (failure to reject is not equivalence, and no equivalence margin was registered); a statement about after-cost value (that is Layer C).

## 2. Q-B: probability of backtest overfitting of the calibration choices (CSCV)

Each configuration run once along the actual 𝒦 chronology (2000-02 … 2011-12, $T=143$), $C_0=€1{,}000$, primary configuration; score = CE-consistent growth, γ = 5; $S=16$ blocks (≈ 9 months each), 12,870 splits. No path violated the wealth constraint.

| Family | $N$ | PBO | median λ | P(IS winner loses OOS) | Frozen choice | Full-path growth of the frozen choice (rank) |
|---|---|---|---|---|---|---|
| P3 (δ) | 6 | **0.096** | 1.79 | 0.48 | δ = 0.25 | −1.2%/yr (2nd of 6) |
| P4 (K, P_min, no-rebuy) | 12 | **0.777** | −0.81 | 0.58 | K = 5, P_min = 0, no-rebuy | +0.6%/yr (5th of 12) |

- **P3.** The in-sample winner is almost always also the out-of-sample winner (PBO 0.10): along this path the ranking of δ is stable across sub-periods, with δ = 0.10 best and smaller δ (more trading) worst. The frozen δ = 0.25, chosen by simulated CE on bootstrap paths, is second on the realized path.
- **P4.** PBO 0.78 is above the 1/2 expected for exchangeable configurations with no skill differences (Proposition 2): the configuration that looks best in one half of the months tends to be below the median in the other half. The P4 ranking on this path is not stable, which is consistent with P4's exploratory status (D-008) and with treating its calibrated settings as one draw, not a finding.
- **The degradation slope is about −1 in both families,** and it is mechanical here: IS and OOS halves are complements of one path, so for a fixed winner $g_{IS}+g_{OOS}\approx 2g_{full}$. It is reported but carries no information in this design.

**Does not justify:** a statement about the calibration procedure actually used (selection by CE over 500 / 20 bootstrap paths of 120 months, `phase6_calibration_k.md`), which CSCV on one realized path only approximates; any change to the frozen choices; any out-of-sample claim (𝒦 is the calibration block). With $T=143$, PBO itself is noisy.

## 3. Disclosure

The P3 PBO value was printed once by an unlogged smoke run of `pbo_k.py` before the logged run (s3 commit `719249b`). The logged run reproduces it exactly; nothing was chosen or changed in between. Smoke runs no longer print results. The SPA run's YAML file was written by a `--no-log` rerun with the same seed (`b8fd230`) after the logged run failed while writing it; its rows equal the logged ones. The rerun `15e6415` (D-014) was made after the first results were known.

## 4. Conventions recorded in the spec

M4's forecast is constant across industries in 84 months; its IC is set to 0 there (spec §9, D-014). $T = 284$ rather than 285 (no next-month return for the last 𝒪 month).
