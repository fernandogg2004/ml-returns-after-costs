# Phase 5b: Event-driven portfolio and tax simulator, specification

**Status:** approved 2026-11-20 (all six assumptions in §8 and the three input proposals).
**Implements:** `RESEARCH_PLAN.md` §7.1 (event chronology), §7.2 (state, admissibility) and §8, on top of the **approved** `docs/math/tax_scope.md` (FIFO, two-month rule O1-a/O2-a/O3-a, art. 49 netting, 30-June settlement) and `config/frictions.yaml`.
**The simulator is policy-agnostic.** Policies (Phase 5) only *propose* orders. The simulator *executes, prices, taxes and audits* them. Utility is evaluated only on wealth the simulator produces.

---

## 1. Assets, prices and units

- **Tradable assets:** 49 synthetic industry ETFs plus the P0 market ETF (`_MKT`). All are **accumulating** UCITS ETFs quoted in **EUR** (approved), so there are no dividends at investor level.
- **Price index** of asset $j$ on path day $d$: $P_{j,d}=P_{j,d^-}(1+r^{EUR}_{j,d})(1-\kappa_j)^{1/252}$, with $P_{j,0}=1$.
  - $\kappa_j$ is the annual TER, as a *modeling assumption* (pre-registration §1.1: TER drag only, no tracking error).
  - $r^{EUR}$ comes from `daily_eur.parquet` for the days of the (resampled) source month.
- **Execution price.** A buy pays $P(1+s)$; a sell receives $P(1-s)$, where $s$ is the half-spread on the execution day's close (approved execution proxy). The spread is part of the price, not a fee (tax_scope §2, art. 35).
- **Units:** cash in EUR; holdings in fractional ETF units. Plan instalments are rounded to 4 decimals (frictions); regular orders below **€1** are not placed (TR fractional minimum) and are logged.

## 2. Calendar of a simulated path

- A path is a sequence of $H$ months, e.g. $H=120$. Path month $k$ takes its daily returns, trading days and plan day from its **source month**: the historical month drawn by the bootstrap, or the actual month in a historical replay.
- **Path dates** are synthetic, starting at 2000-01 for path month 0. Tax years are calendar years of path dates, and two-month windows are measured on path dates. So every path has well-defined tax years and windows regardless of which source months it reuses.
- **Plan day:** the first trading day on or after calendar day 2 of the month (frictions primary; day 16 is the sensitivity case).

## 3. Event chronology for path month $k$ (plan §7.1, made exact)

| Step | Timestamp (path) | Event |
|---|---|---|
| 1 | close of the last trading day of month $k-1$ | **Decision.** The policy sees $\mathcal F$ (features, forecasts and risk for the source month, plus the state $S$, including the **provisional** tax state, tax_scope §5). It returns (a) the plan allocation for month $k$, as € per asset summing to the contribution $a$, and (b) discretionary orders: sells in units, buys in €. |
| 2 | calendar day 1 of month $k$ | **Contribution** $a$ (€100 primary) is credited to cash. |
| 3 | close of the **first trading day** of month $k$ | **Regular orders execute.** Sells first, then buys, each at fee $F$ (€1) plus spread. Sale proceeds are usable for same-day buys (*assumption*: TR buying power is immediate). A buy is cut to available cash **minus the month's plan reserve** (instalments plus plan fees; amendment S-1, `policies.md` §9, approved 2026-11-20); if it would fall below €1, it is dropped and logged. |
| 4 | close of the **plan day** | **Plan instalments execute** at fee $F_{plan}$ (€0 primary) plus spread. If cash is below the month's total instalment, the **whole month's plan is skipped** (no partial execution per frictions; all-or-nothing is the proposed *assumption*, since TR's execution order across a customer's plans is not published). Each skip is logged. |
| 5 | at each execution | Lots are appended (FIFO). Sells consume lots, realized results are recorded, and the trade log is updated. |
| 6 | 30 June of each year $y+1$ | **Tax for year $y$** is computed **offline and exactly** from the full trade log, with the two-month windows of Nov–Dec $y$ closed by end-Feb $y+1$ (tax_scope §4), and debited from cash. If cash is insufficient: a **forced sale** (§4). |
| 7 | close of the last day of month $H-1$ | **Terminal liquidation.** Sell everything (regular fees and spread), compute the final year's tax immediately (convention), and pay it. Report pre-liquidation wealth and after-tax liquidated wealth. |

**Initial capital** $C_0$ is credited at step 2 of month 0, and the policy's first orders execute at step 3 (pre-registration: identical mechanics for active and passive policies).

## 4. Cash feasibility and admissibility (plan §7.2)

- **Invariant:** cash ≥ 0 at every execution timestamp. Orders that would breach it are trimmed (buys) or rejected, and logged. No negative balances, no leverage.
- **Forced sale for tax (proposed rule):** sell units of the **largest position by market value** (FIFO lots) for gross proceeds max(shortfall + F, €1), repeating if needed. The €1 floor is the minimum order (amended in Phase 6(h3e): with F < €1, a sale for shortfall + F could fall below the minimum, be dropped, and leave the tax underpaid). The forced sale is itself taxable and enters the next year's computation. Each one is reported.
- **Proposition 1 (non-empty admissible set, under the stated assumptions).**
  - *Assumptions:*
    - contributions $a\ge0$ are deterministic
    - $F_{plan}=0$
    - prices are strictly positive
    - tax for year $y$ is at most 30% of the year's positive net gains (savings scale)
  - *Claim:* the passive policy P0 (plan-only, never sells) is admissible, i.e. cash never goes negative and the forced-sale rule can always pay tax.
  - *Proof sketch:*
    - P0 never realizes gains before $T$, so annual tax is 0.
    - Plan buys never exceed cash (all-or-nothing rule).
    - At $T$, liquidation proceeds $\sum_j q_jP_j(1-s)-nF$ exceed tax ≤ 0.30 × (gains) whenever $s<1$ and proceeds exceed $nF$. ∎
  - **Utility requires $W_T>0$.** For tiny $C_0$ and many positions, fees can exceed wealth. The simulator **asserts $W_T>0$** wherever utility is evaluated and **reports every violation** (plan §7.2). It never clips.

## 5. State and data structures

$S=(h,c,L,D,G,\tau)$ (plan §7.2), concretely:
- **holdings $h$:** units per asset; **cash $c$**
- **lots $L$:** per asset, an ordered list of (date, units, unit cost incl. fee)
- **deferred-loss ledger $D$:** per asset, attachments (units, loss per unit) under tax_scope §3
- **tax accumulators $G$:** per year, the (b) component and carryforwards with ages
- **calendar $\tau$:** path date, plan day, tax-year position
- **trade log:** every order with timestamps, price, spread cost, fee, units, and the lots consumed. This is the single source for the offline tax computation and all audits.

The **tax engine** is a pure function `tax_for_year(trade_log, year, carryforwards) -> (tax, new_carryforwards, deferred_ledger)`, implementing tax_scope §3–4 exactly. The simulator calls it; the policies only get the provisional version.

## 6. Outputs per path

- Terminal wealth, pre-liquidation and after-tax liquidated.
- The wealth decomposition $W_T=C_0+\sum a+\text{net profit}$ (plan §9.4).
- Totals of fees, spread costs, taxes and deferred losses.
- Counts: orders, forced sales, plan skips, dropped sub-€1 orders, $W\le0$ violations.
- Monthly wealth path, for time- and money-weighted returns and drawdowns (Phase 6).

## 7. Validation protocol (acceptance tests)

1. **Tax cases C1–C10** from tax_scope §7, run **through the simulator** (orders → trade log → tax engine), reproducing the hand-computed amounts to €0.01.
2. **Frictionless identity:**
   - Set $F=F_{plan}=s=\kappa=0$ and tax off.
   - Then P0's terminal wealth equals $C_0\prod(1+r)+\sum_k a\prod_{\text{after }k}(1+r)$, computed independently from returns (exact to 1e-9 relative).
3. **Property tests (hypothesis)** on random order sequences and price paths:
   - cash ≥ 0
   - **cash conservation:** $c_T=c_0+\sum a-\sum\text{buys}-\sum\text{fees}+\sum\text{sells}-\sum\text{tax}$
   - lots sum to holdings, with FIFO order kept
   - **tax_scope Proposition 2:** total recognized result + outstanding deferred = economic result
   - tax is non-negative, and the savings scale's bounds hold for each year
4. **Edge cases:**
   - plan skipped on insufficient cash
   - forced sale to pay tax, and its tax recorded the next year
   - sub-€1 orders dropped
   - a $W_T\le0$ violation is reported, not clipped (constructed with huge fees)
   - terminal liquidation with an open two-month window
5. **Determinism:** the same path and policy give bit-identical outputs.
6. **Dimensional check:** every monetary quantity is in EUR; units × EUR price = EUR.

## 8. Prerequisites and decisions

**Inputs that must be fixed before any Phase 5 result** (they are parameters here, not hard-coded):
- **(i) TER $\kappa$:**
  - P0 S&P 500 UCITS ETF and the synthetic industry ETFs. Verify on issuer pages and enter in `frictions.yaml` with source and date.
  - Proposal: the P0 TER from a large S&P 500 UCITS ETF, and the industry TER from S&P 500 sector UCITS ETFs.
- **(ii) Half-spread $s$:**
  - The approved plan is to estimate it from quote data. No free quote data exist for synthetic ETFs.
  - Proposal: Corwin–Schultz / Abdi–Ranaldo estimates from daily OHLC of a few real UCITS sector ETFs on Xetra (public data; needs your download permission), with scenario values around the estimate.
- **(iii) FX markup:** zero for ETF trades. TR's EUR quotes already embed FX in the spread, and accumulating ETFs pay no foreign-currency dividends. Proposal: drop this item, logged as no longer needed.

**Modeling assumptions to approve:**
1. Regular orders execute at the close of the **first trading day** of the month after the decision.
2. Sale proceeds are usable for same-day buys.
3. The contribution arrives on **calendar day 1**, before both execution steps.
4. The month's plan is **all-or-nothing** when cash is insufficient.
5. The **forced-sale rule** for tax: the largest position first.
6. **Synthetic path calendar** from 2000-01, with tax years and windows on path dates.

**Implementation batches (each ≤ ~150 lines with tests):**
- (a) price index and path calendar
- (b) lots and FIFO
- (c) tax engine (two-month rule, art. 49, scale) with C1–C10
- (d) the order-execution engine with the chronology and cash checks
- (e) tax payment, forced sales and terminal liquidation
- (f) property tests and the frictionless identity

**Study more deeply** 📚: the AEAT *Manual IRPF 2025*, ch. 11–12 (the reference for the tax engine).
