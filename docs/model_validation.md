# Model validation document (in the style of SR 11-7)

> **Scope.** The whole decision pipeline: data → forecasts → risk → policies → simulator and tax engine → evaluation. "The model" below means that pipeline.
> **Style.** Section order follows RESEARCH_PLAN.md §11.2 and the structure of the Federal Reserve / OCC *Supervisory Guidance on Model Risk Management* (SR 11-7, 2011): conceptual soundness, ongoing monitoring, outcomes analysis.
> **Status.** This is a self-assessment by the developer. It is **not** an independent validation, which SR 11-7 requires for effective challenge; §8 lists what an independent validator should redo.
> **Sources.** Every number is cited from a committed result note. No new computation was made for this document.

## 1. Purpose, intended use and users

**Purpose.**
- Estimate, for a small Spanish retail investor, the after-tax certainty-equivalent value Δ(C₀) of trading on ML return forecasts instead of holding a passive ETF savings plan.
- Locate the capital levels, if any, where that value is positive.

**Intended use.**
- Research and education: a pre-registered empirical study and a CV piece.
- The outputs are statements about policies under a specified friction model, with their evidential status.

**Not intended for:**
- personalized investment advice;
- live trading;
- choosing a policy for an individual;
- any universe, broker or tax system other than the one specified.

The developer is not a licensed adviser. A live "recommended policy" output was deliberately deferred (Phase 8 plan, decision 4).

**Decision supported.** "Is it worth paying for and acting on ML signals at my capital level?" The answer is given as bands and break-even sets, never as a single recommended action.

## 2. Model design and conceptual soundness

| Component | Design | Specification | Main reference |
|---|---|---|---|
| Data | 49 Fama–French US industries; daily and monthly; EUR via ECB rates; point-in-time; snapshot hashed (CRSP 202609 vintage) | `docs/math/data_layer.md` | French data library |
| Features and target | 8 industry characteristics, cross-sectionally normalized at month t; target: demeaned next-month EUR return | `return_forecasting.md` §1–2, `factor_research.md` | see `literature_review.md` |
| Forecasts | M0 zero, M1 historical mean, M2 OLS-3, M3 ridge, M4 elastic net, M5 LightGBM; yearly walk-forward with purges (D-005); validation strictly before each test year | `return_forecasting.md` §3–4 | Gu, Kelly and Xiu (2020) |
| Risk | Ledoit–Wolf, 60 EUR months (D-007); GARCH, HAR and EWMA volatility (descriptive) | `risk_models.md` | Ledoit and Wolf (2004b) |
| Target | w* = argmax over the simplex of μ'w − (γ/2) w'Σw, solved by Frank–Wolfe with a gap certificate | `policies.md` §1 | — |
| Policies | P0 passive plan; P1 monthly rebalance to w*; P2 contribution-only; P3 no-trade band δ; P4 single-period MIQP with fixed costs and cardinality (exploratory, D-008) | `policies.md` | Constantinides (1986); Liu (2004) |
| Simulator and tax engine | event-driven monthly chronology; €1 orders; savings-plan calendar; half-spreads measured from Xetra XLM (D-006); TERs; IRPF savings-base brackets; FIFO lots; two-month rule; loss offsets | `simulator.md`, `tax_scope.md` | Ley 35/2006 (IRPF) |
| Evaluation | Δ(C₀) = CE_γ(A) − CE_γ(P) on common paths; two-level stationary bootstrap; simultaneous sup-t bands; break-even sets; crossing counts | `evaluation.md` | Politis and Romano (1994) |

**Labelled results the design relies on:**
- *Lemma:* pre-1999 USD training is currency-neutral for the cross-sectional rank target (prereg §1.2).
- *Lemma 1:* the CE at zero wealth (`evaluation.md` §3).
- *Lemma 2:* bounds on the transfer coefficient (`diagnostics.md`).
- *Proposition:* VOI ≥ 0 when information is free and the policy sets are nested (plan §1.3). The empirical VOI of an estimated policy need not be ≥ 0; this gap is part of the finding.

**Information-set control.** The decision for month m sees only the forecast, covariance and target formed at origin m − 1 (`bundles.py`). Tests assert this for P1–P4.

## 3. Assumptions and limitations

**Modeling assumptions** (labelled as such in the specifications):
1. **Hypothetical UCITS sector ETFs** replicate the 49 industries, with TER drag and no tracking error (D-002; bias report §6.3). Real sector ETFs exist mostly since 2015, and for about 11 sectors.
2. **The 2025–26 Spanish tax law** is applied to every simulated tax year (D-003).
3. **Fees and spreads are as verified in December 2026** (`config/frictions.yaml`, each with source and date). The savings-plan fee: €0 is primary and €1 is a sensitivity (D-001).
4. **Source revisions are negligible.** French's files are one vintage, and past values can be revised. This cannot be quantified without archived vintages (bias report §6.1).
5. **BE/ME availability** follows the Fama–French June convention and is not verified against filing dates (bias report §6.2).
6. **The bootstrap world:** stationary blocks of monthly bundles (returns paired with the signals of the month before). Block length 2, chosen on 𝒦.
7. **No risk-free rate.** Sharpe ratios are raw and labelled as such (`diagnostics.md` decision 7).

**Known limitations and defects:**
- **Conservative bands with a biased point estimate.** At H = 120 the bands are valid but very conservative (coverage 1.00 in a synthetic world). The point estimate is biased upward by about 0.44 σ̂ (`coverage_diagnosis.md` §6, §8). Low power is the main limitation of the H4 non-rejection.
- **Coverage was studied only partly.** The study covered P2 − P0 at 3 grid points in a synthetic world. Applying it to P3 − P1, 10 points and 𝓔 is an extrapolation (secondary note).
- **P4 is exploratory.** Its MIQP has a 20 s limit, and its budget is smaller (D-008).
- **P4 is not exactly reproducible on other hardware (found 2026-12-14).** The 20-s limit counts wall-clock time and usually binds, so P4's orders depend on the machine and on its load; the confirmatory and holdout runs solved P4 on one Windows machine, partly alongside other jobs. On one origin, a GitHub Linux runner returned different holdings in 4 of 12 accounts, never better, by at most 1.7·10⁻⁴ of wealth in the one-month objective (`docs/math/live_record.md` §5). P4's reported numbers are a property of that run, not exactly reproducible elsewhere; P0–P3 and every forecast are.
- **P0's cash-share diagnostic is not meaningful.** The weight recorder counts only industry ETFs; no result uses this number.
- **Two bugs fixed and rerun with the same seeds:**
  - D-010: FIFO rounding, which made the first confirmatory launch fail with no output.
  - D-011: forced sale for tax, which affected the f0 secondary scenario.
- **Provenance:** the realized 𝓔 run records commit `8ef95f8`. The script content is identical to `1cda073` (diagnostics note).

## 4. Data

| Item | Content |
|---|---|
| Sources | French 49-industry portfolios (monthly and daily), FF3 factors, ECB USD/EUR reference rates, FRED GS10, TB3MS, BAA and AAA, Deutsche Börse XLM statistics (`config/data_sources.yaml`) |
| Snapshot | 2026-11-19; manifest SHA-256 in `config/data_snapshot.yaml`; M_end = 2026-09 |
| Holdout | 2023-10..2026-09; dropped on every load by `guard` / `guard_daily`. It was opened once, through `open_holdout`, after the freeze (`experiments/holdout_access.log`) |
| Survivorship | none at the asset level. French includes delisted firms and their delisting returns, and industry membership is point-in-time (bias report §1) |
| Currency | monthly EUR label vs compounded daily EUR returns: median 1.03 bp, 99th percentile 16.0 bp, about the same as French's own USD monthly/daily difference (bias report §4) |
| Macro revisions | checked against ALFRED: no material revision (bias report §6.4) |
| Holdout-touch disclosure | Phase 1 structural diagnostics read raw files through 2026-09 before the lock existed. No model, label or portfolio quantity was computed on holdout months (bias report §6.5) |

## 5. Performance testing

### 5.1 Implementation testing

- **348 automated tests**, all passing at the last commit:
  - unit tests for every formula;
  - property-based tests (hypothesis);
  - simulation-recovery tests;
  - hand-computed IRPF cases, including two-month-rule edge cases;
  - information-set tests;
  - determinism under different worker counts.
- **No network calls:** tests run under pytest-socket.
- **Static checks:** ruff and strict mypy in pre-commit and CI.

### 5.2 Estimator validation

- **Coverage of the Δ bands** in a synthetic world with a known Δ:
  - pass at H = 120 (coverage 1.00 against a threshold of 0.919);
  - pass at H = 24.
  - Both are conservative, so nominal coverage is not claimed (`coverage_diagnosis.md`).
- **Common random numbers:** the variance reduction was measured (`phase6_crn_diagnostic.md`).
- **Exact reproduction:**
  - The holdout refit reproduced the committed Phase 3 forecasts to 1e-10 (392 rows; 2,156 rows in the smoke run).
  - The target QPs reproduce to 1e-12.
  - The rebuilt R0 paths reproduce all 40,000 committed terminal wealths.

### 5.3 Outcomes: the pre-registered tests

| Layer | Hypothesis | Result | Note |
|---|---|---|---|
| A | H1: characteristic IC ≠ 0 (Holm over 8) | not rejected for any characteristic | phase 2 |
| A | H1-model: forecast IC > 0 (Holm over 2) | not rejected; ridge Holm p = 0.082, M5 p = 0.085 | phase 3 |
| A | H2: LightGBM lower MSE than ridge / elastic net | not rejected | phase 3 |
| — | H3: deep volatility models (LSTM, TCN) vs GARCH-N | inconclusive | `docs/results/h3_deep_volatility.md` |
| C | H4: P2 − P0, P3 − P0 ≠ 0 (simultaneous, 0.975 each) | not rejected at any C₀; point estimates −7% to −22% of the amount paid | confirmatory |
| C | H5: P3 − P1 > 0 (simultaneous 0.95) | rejected for C₀ ≤ €10,000; lower band ends €377–1,412 | confirmatory |

**Holdout (descriptive, one path):**
- M5 IC 0.013 (t = 0.44); M3 IC 0.036.
- P0 has the highest W_T at most C₀ ≥ €1,000 (holdout note).

**Overfitting control.** Deflated Sharpe ratios with N = 91 logged trials: no active policy's realized-path Sharpe passes (DSR ≤ 0.043).

**Data snooping (added 2026-12-14, diagnostic).** Hansen's SPA and White's Reality Check over the 21 searched signals on 𝒪, with the size measured at the data's own dependence: p_SPA = 0.47, stepM empty; loss version (M1–M5 vs M0) p_SPA = 1.0. PBO by CSCV on the realized 𝒦 path: 0.10 for the P3 δ family, 0.78 for the P4 family (exploratory, D-008). See `docs/results/data_snooping.md` (rerun 2026-12-16 after the fix D-014; p_SPA unchanged at 0.47). With the deep return models added, 29 signals: p_SPA = 0.52 (`docs/results/deep_forecasting.md`).

**Alternative targets and policies (exploratory, added 2026-12-17).** A CVaR target, a robust target (κ = 1) and a one-step lookahead policy (P5) were each compared with P2 and P3 on 𝓔. Every simultaneous band contains 0: inconclusive, not equivalence. Calibration on 𝒦 had preferred P2 to P5. See `docs/results/tail_risk.md` and `docs/results/adp.md`.

## 6. Sensitivity analysis

- **22 secondary scenarios** (one change each from the primary): γ, contribution, horizon, fee, plan fee, plan day, spread, tax on/off, tax readings, the two-month rule, VOI (M0 forecasts) and the Kelly target.
  - The sign of H4 is negative in all of them.
  - P3 − P1 is positive at every C₀ in every scenario (secondary note).
- **Shapley decomposition of P3 − P1** over {fee, spread, tax}:
  - the €1 fee is about 20% of the gap at C₀ = €1,000;
  - the frictionless gap is the largest share, 73–91% across C₀;
  - taxes narrow the gap (diagnostics note §5.2).
- **Horizon (D-009, H = 24):** same pattern; coverage studied and conservative.
- **Bias sensitivity (an approximation, not a correction):** shifting the bands by −0.44 σ̂ keeps H5 rejected only for C₀ ≤ €1,000 (confirmatory note).

## 7. Ongoing monitoring (for a Phase 7 deployment; not active)

The triggers below are **proposed** values, set by judgment. None was calibrated or pre-registered.

| Metric | Frequency | Trigger for review |
|---|---|---|
| Broker fee, plan fee, plan eligibility (`frictions.yaml`) | monthly | any change; rerun the affected scenarios |
| Spanish savings-base brackets, two-month rule | yearly (budget law) | any change |
| Xetra half-spreads of the target ETFs | quarterly | outside the S0–S3 scenario range |
| Rolling 36-month M5 IC | monthly | mean below −0.05 or above +0.10, which is outside anything seen in 2000–2026; recheck for leakage or a regime change |
| Realized turnover and orders of the active policy | monthly | more than 2× the 𝓔 realized-path figure at the same C₀ |
| French data vintage | at each refresh | any revision of past returns above 1 bp |
| Pipeline integrity (frozen model, refit schedule, tests) | each run | any test failure or hash mismatch |

**Outcomes analysis.** Compare realized after-tax wealth with the P0 benchmark every year, reported as a single path with no inference. Re-estimating Δ needs at least 10 more years of data.

## 8. Risk rating and effective challenge

**Risk rating:**
- **Medium** for the intended use (research, no capital at risk). The main risk is misreading: treating the H4 non-rejection as "ML is worthless" or "passive wins", or treating point estimates as recommendations. The results notes and the README carry explicit "does not justify" sections against this.
- **High** if used for real allocation decisions. The reasons: a hypothetical ETF universe, a single tax-law vintage, bands with low power, and no independent validation.

**What an independent validator should redo:**
1. A fresh-seed coverage study for P3 − P1 at all 10 grid points, and on bootstrap worlds built from 𝓔 rather than the synthetic world.
2. An independent re-implementation of the IRPF engine, checked against the hand cases and a Spanish tax adviser's worked examples.
3. The bias of Δ̂ at H = 120 (about 0.44 σ̂, measured for P2 − P0 only), and whether a bias-corrected estimator changes H5 at €2,500–10,000.
4. A real-ETF universe (about 11 UCITS sectors, 2015 onwards) as an out-of-design check of the hypothetical-ETF assumption.
5. The rule that chose M5 for Layer C. It was a tie-break on validation loss, not a performance claim; check whether M3 changes any confirmatory reading.
6. The experiment log against the commit history, so every logged row precedes its result file (rule 7).

## References

- Board of Governors of the Federal Reserve System and OCC (2011). *Supervisory Guidance on Model Risk Management*, SR 11-7.
- The full bibliography is in [literature_review.md](literature_review.md).
