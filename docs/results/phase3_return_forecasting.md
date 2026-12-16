# Phase 3 results: return forecasting (design R3)

**Run:** `scripts/phase3/run_forecasting.py` at commit `5fbd7e7` (clean tree), snapshot hash `b0be0249…`, 2026-11-20. Outputs are in `experiments/phase3/`, including `forecasts.parquet`, every out-of-sample forecast. All tests are in `experiments/log.csv`.
**Specification:** `docs/math/return_forecasting.md` (amended §4), D-005.
**Sample:** test feature months 2000-01 → 2023-08 (T = 284; 13,916 industry-months). No holdout access was logged.
**Tuning trials:** 76 configurations × 24 refits.

---

## 1. Confirmatory

**H1-model.** Is the mean IC of the forecast above 0? One-sided, NW (L = 5), fixed-$b$ one-sided 5% critical value 1.671, Holm across 2.

| Model | Mean IC | SE | t | One-sided p | Holm p | Reject at FWER 5%? |
|---|---:|---:|---:|---:|---:|:-:|
| M3 ridge | 0.0245 | 0.0141 | 1.74 | 0.041 | **0.082** | no |
| M5 LightGBM | 0.0195 | 0.0142 | 1.37 | 0.085 | 0.085 | no |

**H2.** Does LightGBM have lower monthly cross-sectional MSE? One-sided DM, Holm across 2.

| Comparison | t | One-sided p | Holm p | Reject? |
|---|---:|---:|---:|:-:|
| M3 ridge vs M5 | −0.15 | 0.560 | 0.734 | no |
| M4 elastic net vs M5 | 0.34 | 0.367 | 0.734 | no |

**H2-aux (Clark–West, OLS-3 nested in the ridge feature set):** t = 0.51, one-sided p = 0.30.

**Result.**
- **Neither H1-model nor H2 is rejected.** Ridge's IC is individually significant at 5% (it also exceeds the fixed-$b$ critical value), but it does not survive the pre-registered Holm correction.
- There is no evidence that the nonlinear model forecasts better than the regularized linear ones.

## 2. Exploratory

- **Out-of-sample $R^2$ against the zero forecast (M0) is negative for every model.** This is the key qualitative finding:

  | Model | vs M0 (zero) | vs M1 (historical mean) |
  |---|---:|---:|
  | M2 OLS-3 | −0.015% | +0.214% |
  | M3 ridge | −0.159% | +0.071% |
  | M4 elastic net | −0.250% | −0.020% |
  | M5 LightGBM | −0.187% | +0.042% |

  Positive rank ICs with negative $R^2$ mean the forecasts **order** industries slightly better than chance, while their **magnitudes** add more noise than signal. The industry historical mean (M1) is worse than zero.
- **Model Confidence Set (90%):** all six models are retained (minimum MCS p = 0.286, elastic net). The zero forecast has p = 1. The data cannot distinguish any model from no forecast.
- **DM, ridge vs LightGBM, by half:** 2000–2011 p = 0.59; 2012–2023 p = 0.51. There is no sub-period in which LightGBM is better.
- **Forecast stability** (mean month-to-month rank correlation of forecasts): OLS-3 0.89, elastic net 0.65, ridge 0.63, LightGBM 0.56. (Corrected 2026-12-16, D-014: the elastic net was first reported as 0.70, which ranked rounding errors in 48 of its 84 constant months; 0.65 uses the 196 pairs of consecutive non-constant months.) This feeds the transfer coefficient in Phase 6: less stable forecasts imply more turnover.
- **Tuning at grid edges:**
  - Ridge chose the **largest** penalty (λ = 10⁴) in 6 of 24 years, i.e., it shrank essentially to a zero forecast. That is consistent with a weak signal. A wider grid would only allow even more shrinkage, so it would not create signal.
  - LightGBM hit a boundary once (1 tree, a near-constant forecast). It used very few trees (≤ 23) in 8 of 24 years.

## 3. Pre-registered Layer-C model choice (pre-registration §7)

- **Rule:** the lower mean validation loss pooled over the refits with test years in 𝒦 (2000–2011).
- **Ridge 0.0030191 vs. LightGBM 0.0030110 → M5 LightGBM.**
- The margin is tiny (0.3%), and the rule is binding regardless. It used only validation losses, and it is logged.

## 4. What these results justify, and what they do not

**Justified:**
- There is **no confirmatory evidence** at FWER 5% that the pre-registered ML forecasts carry positive cross-sectional predictive information over 2000–2023. The ridge result is borderline (Holm p = 0.082).
- There is **no evidence that nonlinearity helps** (H2), consistent with the weak signals found in Phase 2.
- **Forecast magnitudes are poorly calibrated** (negative $R^2$ vs. zero). A mean–variance policy that takes $\hat\mu$ at face value will mostly trade noise. The plan's estimation-error treatment (§7.6: shrinkage of $\hat\mu$, transfer coefficient) is therefore central to Phase 5, not optional. The pre-registered policies are unchanged; this is an observation about inputs, not a design change.

**Not justified:**
- "The forecasts are useless" or "equivalent to zero." No equivalence margin was registered. The MCS retains every model *including* the zero forecast, which says the data cannot tell them apart, not that they are equal.
- "Ridge is better than LightGBM," or the reverse. H2 is not rejected in either direction, and the Layer-C choice is a rule-based tie-break, not a performance claim.
- Any economic or after-cost conclusion. That is Layer C (Phases 5–6).

## 5. Limitations and process notes

1. **Interpretability is deferred.** SHAP for LightGBM and ridge coefficients by characteristic (spec §6) are not computed, because the adapters do not return fitted models. This needs a small follow-up batch. It is exploratory and affects no test above.
2. **DM validity** with expanding-window estimated models rests on the Giacomini–White framework, which is cited, not proved (spec §6).
3. The Layer-C selection rule was applied **after** this run, but it uses validation losses only, never test outcomes, so the order does not matter for its validity.
