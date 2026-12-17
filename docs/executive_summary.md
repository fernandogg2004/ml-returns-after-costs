# Executive summary

**The Value of Machine-Learning Signals under Fixed Transaction Costs, Periodic Contributions and Capital-Gains Taxation**

*Author: Fernando González González · December 2026 · Pre-registered study; every number below comes from a committed, logged run.*

## The question

Small investors on European neobrokers face costs that are **fixed per order**: €1 at Trade Republic, the case study here. Spanish investors also pay IRPF on realized gains, with FIFO lots and a two-month wash-sale rule. Most of the evidence that machine-learning (ML) return forecasts are valuable is frictionless, or assumes proportional costs, which favour small accounts.

**We ask:** for an investor who starts with €50 to €50,000 and adds €100 a month, does the value of an ML forecast survive these frictions, and from what capital level?

## What we did

- **Universe:** 49 US industry portfolios converted to EUR, standing in for UCITS sector ETFs.
- **Forecasts:** next-month industry returns from 8 characteristics, using ridge, elastic net and LightGBM in a walk-forward with purging (2000–2023).
- **Policies:** five, run on an event-driven simulator with exact FIFO tax lots, the two-month rule, verified fees and measured Xetra spreads:
  - **P0:** passive market-ETF savings plan.
  - **P1:** rebalance monthly to the ML mean–variance target.
  - **P2:** steer only the monthly contribution towards the target.
  - **P3:** trade only when outside a no-trade band.
  - **P4:** optimizer with fixed costs, exploratory.
- **Measure:** the after-tax certainty equivalent (CE) of wealth after 10 years, at risk aversion γ = 5. Differences in CE, Δ(C₀), get simultaneous confidence bands over 10 capital levels, from a two-level bootstrap in which every policy sees the same market paths.
- **Protocol:**
  - Hypotheses, levels and the policy settings were fixed before evaluation.
  - Settings were calibrated on 2000–2011 and evaluated on 2012–2023.
  - A 36-month holdout (2023-10..2026-09) was run once at the end.
  - Every run was logged before its result was read.

## What we found

| Question | Answer | Strength |
|---|---|---|
| Do the forecasts predict industry returns? | Weakly: mean rank IC ≈ 0.02. No characteristic and no model survives the multiple-testing correction. LightGBM is no better than ridge. | Confirmatory, not rejected |
| Do ML-driven policies (P2, P3) beat the passive plan? | **No detectable difference at any C₀.** Point estimates favour passive by 7% (C₀ = €50) to 22% (€50k) of the money paid in, but the bands are 4–5× wider. | Confirmatory, H4 not rejected |
| Does trading less beat naive rebalancing (P3 vs P1)? | **Yes, for every C₀ ≤ €10,000**, simultaneously at 95%. The lower band ends are €0.4–1.4k; the point estimates are €7–17k. | Confirmatory, H5 rejected |
| Is it the €1 fee? | **Only partly.** About 20% of the P3 − P1 gap at C₀ = €1,000 is the fee. The largest part comes from full exposure to the forecast target. | Secondary (Shapley), nominal |
| Does the forecast reach the portfolio? | Barely: the transfer coefficient is ≈ 0 for P2/P3, against 0.30 for the target. | Diagnostic |
| Does it hold out of sample? | Yes, consistent. Holdout IC is 0.013 (t = 0.44); passive ends richest at most C₀ ≥ €1,000. | Descriptive (one path) |

**Extensions, run afterwards.** None gives an improvement the data can detect:

| Extension | Result | Strength |
|---|---|---|
| Deep volatility models (LSTM, TCN) vs GARCH | Inconclusive: neither a difference nor equivalence can be shown | H3, registered before the run |
| Deep return models (five networks, a conditional autoencoder) vs ridge | Not significant (smallest Holm p 0.067) | Exploratory |
| Adjusting for the search over 21 signals (29 with the deep models) | p = 0.47 (0.52): the data are compatible with no signal working | Diagnostic |
| Market expected-shortfall models | Not rejected, on only 3 exceedances | Diagnostic |
| CVaR target and robust target, in P2 and P3 | Every band contains zero | Exploratory |
| P5, a one-step lookahead policy | Calibration preferred P2; on 2012–2023 every band contains zero | Exploratory |

The sign pattern was the same in all 22 secondary scenarios: risk aversion, contribution size, horizon, fee, spread, tax on/off, the two-month rule and the plan fee.

## What it means

1. **For a small investor, the binding constraint is not prediction quality but implementation.** A signal with IC ≈ 0.02 is too weak to pay for the trades needed to follow it. Turning trading off (P2, P3) protects the investor but also discards the signal.
2. **Friction-aware rules are worth having regardless of the signal.** A no-trade band beats monthly rebalancing by a margin that is statistically robust below €10k and economically large.
3. **The theory and the evidence differ, and the gap is the finding.** With free information and the same actions, more information cannot lower optimal expected utility (proved). A *trained, constrained, estimated* policy can still realize negative value. Here it did not realize detectable positive value.

## What it does not mean

- **"ML has no value."** This is a non-rejection, and the bands are known to be conservative at a 10-year horizon. No equivalence margin was pre-registered, so equivalence is not claimed.
- **"Passive beats active."** No band lies below zero.
- **Results for single stocks, other brokers or other tax systems.** Industry portfolios proxy sector ETFs, and today's Spanish tax law is applied to every year.

## Credibility checks

- **Pre-registration and deviations:** the design was pre-registered, and all 15 deviations are documented, including two that corrected errors found after a run.
- **No leakage:** point-in-time data, and a locked holdout opened once through a code guard. The forecasts reproduce the committed ones to 1e-10.
- **Simulation recovery:** the bands were checked on a synthetic world (valid, conservative at H = 120).
- **Tests:** 531 automated tests, including hand-computed Spanish tax cases.
- **Overfitting control:** a deflated Sharpe ratio uses the logged trial count (N = 91). No realized-path Sharpe ratio passes it. The count predates the extensions.
