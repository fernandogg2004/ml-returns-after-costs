# H3: deep volatility models vs GARCH — results

> Spec: `docs/math/h3_deep_volatility.md` (approved 2026-12-14); pre-registration amendment A-1. Code frozen at `fdb2b0d` (development run accepted, V7). Outputs: `experiments/h3/*_O.*`. Log rows `e60daac7737c` (LSTM) and `e1f09389c3be` (TCN), phase "H3", purpose "confirmatory", appended before the results were read. This is the single registered run on 𝒪; 𝓔 and 𝓗 were not used.
>
> Provenance note: the logged git hash carries a `-dirty` suffix. The working tree was clean when the run started (`git status --porcelain` empty); the suffix comes from the run's own log file `run_O.log`, which the shell created in `experiments/h3/` before Python read the hash. The code that ran is exactly `fdb2b0d`.

## 1. Sample

Origins 2000-01 … 2023-08 ($T=284$ months), 49 industries, 13,916 industry-month pairs (common sample for all six models). Annual walk-forward: 8 years training, 2 years validation, test year; width $H\in\{16,32\}$ chosen on validation QLIKE (LSTM chose 32 in 16 of 24 years, TCN in 15 of 24); 5-seed geometric-mean ensemble. Runtime 3.7 h on 10 CPU workers.

## 2. Mean losses on 𝒪 (descriptive)

| Model | QLIKE | MSE (×10⁻⁵) |
|---|---|---|
| LSTM | 0.2420 | 8 |
| GARCH-t | 0.2582 | 8 |
| GARCH-N (benchmark) | 0.2638 | 8 |
| TCN | 0.2773 | 8 |
| EWMA | 0.2848 | 8 |
| HAR | 14.31 | 11 |

HAR's QLIKE is dominated by floored forecasts, as in Phase 4, and is not interpreted (spec decision 1).

## 3. H3 tests (registered)

$\hat\delta_m$ = mean over months of [model's cross-sectional mean QLIKE − GARCH-N's]; negative means the deep model is better. Newey–West HAC, lag 5; Holm over the 2 comparisons within each family; TOST margin ε = 0.0157 (a 20% variance error, Proposition 1).

| Model | $\hat\delta$ | HAC SE | 90% CI | DM p (Holm) | TOST p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| LSTM | −0.0218 | 0.0217 | [−0.0575, 0.0140] | 0.316 (0.632) | 0.611 (0.873) | **inconclusive** |
| TCN | +0.0135 | 0.0138 | [−0.0092, 0.0361] | 0.329 (0.632) | 0.437 (0.873) | **inconclusive** |

- Neither model is significantly better or worse than GARCH-N, and neither is shown equivalent: both 90% intervals reach outside ±ε. The fixed-b TOST decision agrees (not equivalent).
- Size check on the real data's own dependence (AR(1) of the monthly loss differences: −0.001 LSTM, 0.025 TCN): the DM test's measured size is 4.5% for both, so its p-values are reliable. TOST's measured size at the margin is 0% here: with an SE about as large as ε, the test essentially cannot declare equivalence at this $T$, which is what V6 and the development run predicted.

## 4. What drives the point estimates (descriptive, not tested)

- **LSTM's lower mean loss comes from one month.** For the origin 2020-02 (forecasting March 2020, the Covid crash) its loss was 5.4 QLIKE units below GARCH-N's, which alone moves the 284-month mean by about −0.019 of the −0.022. Dropping the three months with the largest absolute differences, the LSTM's advantage becomes +0.001 (slightly worse than GARCH-N). LSTM beat GARCH-N in 49.6% of months.
- **TCN** beat GARCH-N in 47.5% of months; removing its three most extreme months moves $\hat\delta$ from +0.013 to +0.021.
- By year, the sign of the difference changes often for both models (LSTM better in 13 of 24 years, TCN in 9 of 24).
- MCS (descriptive): every model except HAR has an MCS p-value above 0.10 (HAR 0.04); LSTM ranks first.

## 5. Next to the simulation check (V2)

The pre-run simulation (§5 of the spec) found that with 8 + 2 years of data on 49 series, both deep models stayed further from the true variance than GARCH-N, including when GARCH was the wrong model, and met the ε target only with normal shocks. The 𝒪 result is consistent with that expectation: no detectable advantage, and a mean difference driven by single extreme months rather than by a systematic improvement.

## 6. What this does and does not justify

**Justifies:**
- On 2000–2023 monthly industry variance forecasts, under the registered protocol, there is no statistically detectable difference in QLIKE between LSTM or TCN and Gaussian GARCH(1,1).
- The registered margin (a 20% variance error) could not be confirmed either way: the data are compatible with differences in both directions larger than ε.

**Does not justify:**
- "Deep models are as good as GARCH" (no equivalence was shown; failure to reject is not equivalence).
- "LSTM is better" because its mean QLIKE is lowest: the difference is not significant and rests on one crisis month.
- Any claim about portfolio value: H3 compares forecasts only; nothing here was fed into the policies.
- Any claim for other architectures, longer training windows or daily horizons: only the registered design was tested, and V2 suggests the short training window is the binding limit.
