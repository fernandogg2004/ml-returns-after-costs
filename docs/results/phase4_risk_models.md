# Phase 4 results: risk models (design R3, USD risk inputs)

**Run:** `scripts/phase4/run_risk.py` at commit `b49c103` (clean tree), snapshot hash `b0be0249…`, 2026-11-20. Outputs are in `experiments/phase4/*.csv`, with tests in `experiments/log.csv`.
**Specification:** `docs/math/risk_models.md` (option A; §5 amended to the USD market).
**Status of all results:** **descriptive**. The pre-registration makes the core volatility comparison descriptive, and H3 is deferred.
**Sample:** forecast origins 2000-01 → 2023-08 (T = 284), 49 industries. No holdout access was logged. There were no GARCH fallbacks.

---

## 1. Volatility models (next-month realized variance, averaged across industries)

| Model | Mean QLIKE | Mean MSE (×10⁻⁵) | MCS p (QLIKE) |
|---|---:|---:|---:|
| EWMA (λ = 0.94) | 0.285 | 8.3 | 0.041 |
| GARCH-N | 0.264 | 7.7 | 0.041 |
| **GARCH-t** | **0.258** | **7.6** | **1.000** |
| HAR-RV | 14.31 ⚠️ | 10.6 | 0.041 |

- **QLIKE ranking:** GARCH-t < GARCH-N < EWMA.
  - Pairwise DM on QLIKE: EWMA vs GARCH-t, t = 2.60, p = 0.009; EWMA vs GARCH-N, p = 0.046; GARCH-N vs GARCH-t, p = 0.016.
  - The 90% MCS contains **only GARCH-t**.
  - The median fitted ν is **7.75**: fat-tailed daily innovations.
- **On MSE** (less sensitive to small forecasts), no pairwise difference is significant (all p ≥ 0.09).
- ⚠️ **HAR's QLIKE is not informative about its typical accuracy** (diagnostic, logged after inspection):
  - 34 of 13,916 HAR forecasts (0.24%) were negative and were raised to the floor of 10⁻⁶. Linear HAR can predict negative variance.
  - Each floored forecast creates a QLIKE term of up to about 4×10⁴, which dominates the mean.
  - HAR's median per-industry QLIKE is ordinary (0.06–0.20).
  - The result therefore depends on an arbitrary floor. A log-HAR would avoid this, but it is not the pre-registered model. Any switch would need a deviation entry and is **not** made here.

## 2. Covariance (Ledoit–Wolf, 60 monthly USD returns, p = 49)

- **Shrinkage intensity:** median δ = 0.110 (range 0.067–0.211).
- **Condition number of $\hat\Sigma$:** median 193, range 85–437. Well within double-precision limits. No inverse is formed anyway.
- **Out-of-sample realized variance of the global-minimum-variance portfolio:** LW 1.25×10⁻³ vs. sample covariance 4.55×10⁻³ per month, a **73% reduction**. Shrinkage clearly helps in this $p/n=0.82$ regime.

## 3. USD vs. EUR covariance (validity check of option A)

Unconstrained GMV weights computed from USD- and EUR-based LW estimates, over 237 months (2004–2023):
- **mean L1 distance 2.41** (max 3.58)
- **This is large.** Unconstrained GMV portfolios are leveraged long–short and notoriously unstable (Michaud's "error maximization"), so the L1 metric is inflated relative to long-only policies. Even so, Proposition 1's neglected term $2a^\top w$ (the industry-specific FX covariance) is **not negligible** for unconstrained optimization.
- **Consequence:** the policy-level check promised in the spec, under the actual **long-only** constraints and including the certainty-equivalent impact, is **essential** and stays scheduled for Phase 5/6. Option A's adequacy is **not yet established**. If the long-only check also shows material differences, switching to EUR covariance (option B) for 2004+ would need a deviation.

## 4. Market VaR backtests (USD market, zero-mean VaR)

| VaR | Hits / 284 | Rate | Kupiec p (exact) | Kupiec p (asym.) | Christoffersen p_ind | p_cc |
|---|---:|---:|---:|---:|---:|---:|
| 95%, normal | 8 | 2.8% | 0.081 | 0.067 | 0.50 | 0.15 |
| 99%, normal | 1 | 0.4% | 0.29 | 0.21 | 0.93 | 0.45 |
| 95%, t | 8 | 2.8% | 0.081 | 0.067 | 0.50 | 0.15 |
| 99%, t | 0 | 0.0% | 0.066 | **0.017** | n/a | n/a |

- **No backtest rejects at 5% using the exact test.** The 99%-t asymptotic p of 0.017 would have rejected. This illustrates why decisions use the exact p-value (derivations: the χ² test over-rejects at this $T$).
- **Exceptions are fewer than nominal** (2.8% vs. 5%), i.e. VaR is **conservative**. The likely cause is that the VaR assumes zero mean, while the market's mean monthly return is positive. This is a stated simplification, not a model failure.
- Christoffersen is undefined for 99%-t because there are no hits, so no transition can be estimated. It is reported as n/a, not 0.

## 5. What these results justify, and what they do not

**Justified (descriptively):**
- Among the pre-registered volatility models, **GARCH-t gives the best QLIKE forecasts** of industry monthly variance over 2000–2023, and is the only model in the 90% MCS.
- **Ledoit–Wolf shrinkage substantially improves** out-of-sample minimum-variance risk relative to the sample covariance.

**Not justified:**
- That GARCH-t is "significantly better" in any confirmatory sense. These are descriptive comparisons; H3 is not tested.
- That HAR is a poor model. Its QLIKE reflects floor events. On MSE it is not significantly worse.
- That option A (USD covariance) is innocuous for the policies. Unconstrained GMV weights differ materially between USD and EUR covariance, and the decisive long-only check is still to come.
- That the VaR models are well calibrated. They are conservative; their small-sample power is low.

## 6. Process notes (disclosed)

1. The HAR floor diagnostic (34 floored forecasts) was computed **after** inspecting the output. It is logged with a note to that effect.
2. The risk input used downstream will be decided under the spec as approved (GARCH variants for volatility, LW for covariance). Nothing here changes the pre-registered design.
