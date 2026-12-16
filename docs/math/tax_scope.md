# Tax-model scope and specification (Step 0.4)

**Status:** approved on 2026-11-19: scope table, O1-a/O2-a/O3-a primary, the §4 ordering assumption and the §5 online state · Implements `RESEARCH_PLAN.md` §0.4, §7.1(5–8) and §8.
**Rules and values:** `config/frictions.yaml` → `tax:` (approved). Legal references are to Ley 35/2006 (LIRPF) and RD 439/2007 (RIRPF), BOE consolidated text of 18/11/2026, and to the AEAT *Manual práctico IRPF 2025*.

---

## 1. Scope

| In scope | Out of scope (with reason) |
|---|---|
| Realized gains and losses on listed securities via **FIFO lots** (art. 37.2) | Corporate actions other than **splits**: ETF mergers, closures, spin-offs. *Modeling assumption*: none occur. |
| **Two-month rule** (art. 33.5.f): purchases before **and** after the sale, partial deferral, deferred-loss release | Non-listed funds (1-year rule, art. 33.5.g); fund *traspasos*. Not the instruments used. |
| Offsetting within the savings base and **4-year carryforward** (art. 49) | General (labour) base and its interaction. *Assumption*: the personal minimum is absorbed by the general base (approved). |
| Dividends and 19% withholding (art. 101.4); art. 80 credit. **Needed for R1 only**, since R3 uses accumulating ETFs. | Wealth tax (Impuesto sobre el Patrimonio) and solidarity tax. Irrelevant at these capital levels. |
| Tax-year boundaries; settlement on **30 June of year y+1** (approved) | Foral regimes; non-residents; Cuenta Financia Europa (legal status unsettled). |
| Interest on uninvested cash: **ignored** (approved assumption) | — |

**Non-EUR cost bases are handled by construction, not by the tax engine.** TR executes in EUR quotes with FX embedded (Execution Policy; `frictions.yaml → fx_conversion`). Every acquisition and transmission value is therefore an EUR amount at execution, and no FX remeasurement of the basis is needed. This is a *modeling consequence* of the broker's EUR execution. If R1 ever used USD execution, it would need extending.

## 2. Objects and notation

Fix one homogeneous security $i$ (same fund and share class / ISIN; see `frictions.yaml → lot_identification`). Dates are calendar days. "2 months" is the window $W(s) = [s-2\text{m},\ s+2\text{m}]$, with calendar-month arithmetic (e.g., 15 Mar ± 2m = 15 Jan … 15 May).

- **Lot** $\ell = (t_\ell, q_\ell, c_\ell, d_\ell)$:
  - acquisition date $t_\ell$
  - remaining quantity $q_\ell>0$
  - unit acquisition value $c_\ell = (P_\ell Q_\ell + F_\ell)/Q_\ell$ (art. 35.1: the purchase fee is added)
  - attached deferred loss per unit $d_\ell \le 0$, initially 0
- **Ledger** $L^i_t$: the lots in order of $t_\ell$ (ties broken by execution timestamp). FIFO consumes from the front.
- **Sale** at $s$ of $Q$ units with net unit proceeds $v = (P_sQ - F_s)/Q$ (art. 35.2: the sale fee is deducted).
- **Realized result of a sale**, before the two-month rule: $R = \sum_{k} x_k\,(v - c_k)$, where $x_k$ is the quantity taken from lot $k$ by FIFO.

**Units:** all monetary quantities are EUR, quantities are units of the security (fractional, 4 decimals per `frictions.yaml → plan_amount_rounding`), and rates are dimensionless. *Numerical convention:* within a sale of $Q$ units, quantities within $\max(10^{-9}, 10^{-12}Q)$ of zero are zero; summing $n$ lots and subtracting them one by one differ by up to about $narepsilon Q$, so an absolute tolerance alone fails for large $Q$ (D-010).

## 3. The two-month rule as an algorithm

For a sale at $s$, split the FIFO slices into **gain slices** ($v\ge c_k$) and **loss slices** ($v<c_k$). Let $Q^-$ be the number of units in loss slices and $\bar\lambda = \frac{1}{Q^-}\sum_{k\in\text{loss}} x_k(v-c_k) < 0$ their average unit loss.

**Repurchase count** $n(s)$, following the AEAT 2025 procedure:
1. $H^+ =$ units held immediately after the sale. $B^{pre}=$ units bought in $[s-2\text{m}, s)$ that are still held after the sale.
2. **Prior window:** $n^{pre} = \min(H^+, B^{pre})$.
   **Exception:** $n^{pre}=0$ if there was exactly one purchase operation in $[s-2\text{m},s)$ and zero units were held at $s-2\text{m}$.
3. **Posterior window:** $n^{post} =$ units bought in $(s, s+2\text{m}]$.
4. $n(s) = \min\big(Q^-,\ n^{pre} + n^{post}\big)$ under **interpretation O1-a** (the windows add up, capped by the units sold at a loss).

**Deferral:** the amount $D(s) = n(s)\,\bar\lambda$ is removed from the year-$y(s)$ result and attached, as $d_\ell \mathrel{+}= \bar\lambda$ per unit, to the $n(s)$ units "considered repurchased". These are the qualifying prior-window units first, most recent first, then posterior-window units in date order.

**Release:** when units carrying $d_\ell$ are later sold at $s'$, the attached amount enters the year-$y(s')$ result if that sale is **definitive**, meaning no homogeneous purchase in $W(s')$. If it is not definitive, the attachment moves to the units counted as repurchased at $s'$, chaining by the same rule. *Modeling assumption*: a chained attachment follows the same per-unit logic.

**Open interpretations, implemented as scenarios. Material: please approve the primary choices.**

| ID | Question | Primary (proposed) | Alternative |
|---|---|---|---|
| O1 | How the prior and posterior windows combine | (a) additive, capped at $Q^-$ | (b) $\max(n^{pre}, n^{post})$ |
| O2 | Can one purchased unit block several loss sales? | (a) no: a unit counted as repurchased is consumed for that purpose | (b) yes: no consumption (more deferral, conservative) |
| O3 | Unit of application of the loss | (a) per sale, on its loss slices only | (b) on the sale's **net** result, if negative |

*Why these primaries:* O1-a and O3-a follow the AEAT's per-unit wording most literally. O2-a avoids double-counting a single purchase, which no AEAT text endorses. Δ(C) is reported under the primary choices, with the alternatives as sensitivity checks. These readings are **not settled law**.

## 4. Annual liquidation (art. 49) and timing

Per tax year $y$ (calendar year):
- **Component (b), gains and losses:** $G_y = \sum$ recognized sale results, including releases and excluding deferrals.
- **Component (a), capital income:** $A_y =$ dividends (0 under R3), with interest ignored.
- **Netting:**
  1. Each component nets within itself.
  2. A negative balance in one component offsets the other's positive balance, up to 25% of it.
  3. Any remaining negative balance carries forward up to 4 years, oldest first, used at the maximum amount each year (art. 49.2).
- **Ordering, *assumption* to confirm against the AEAT chapter on integration:** current-year netting first, then prior-year carryforwards in the same order, all within one shared 25% cap.
- **Under R3, (a) ≡ 0,** so only the (b) component with carryforward is active, and the ordering assumption does not bind for the primary design.
- **Savings base:** $B_y \ge 0$. **Tax:** $T_y = S(B_y)$, with $S$ the combined scale in `frictions.yaml`.
- **Settlement:** $T_y$, minus any withholding already paid, leaves cash on **30 June of $y+1$** (approved).
  - *Feasibility*: the simulator must hold enough cash then. If it doesn't, the policy must sell, at a fee and with possible tax consequences, before that date.
  - An infeasible path is **reported**, never silently clipped (plan §7.2).
- **Exactness of the year-end result:** a sale in Nov–Dec of $y$ has its posterior window close by end-Feb of $y+1$, before the settlement date. The simulator therefore computes $T_y$ **exactly (offline)**, with no provisional values in realized wealth.

**Terminal liquidation at $T$:** sell all holdings at $T$.
- $H^+=0$, so every terminal sale is definitive and all attachments are released.
- Tax for the final year is settled at $T$ (convention: immediately, not on 30 June).
- Report both **pre-liquidation wealth** and **after-tax liquidated wealth** (plan §7.1(8)).

## 5. Online (policy) vs. offline (simulator) tax state

At a decision date $t$, a sale made in $(t-2\text{m}, t]$ can still be hit by future purchases. The **provisional state** $\tilde D_t$ used by policies treats as already made:
1. all purchases executed up to $t$
2. the **scheduled plan purchases** in each open window. These are known at $t$, because contributions and plan dates are deterministic and pre-announced (plan §7.1(1)).

Discretionary future buys are not anticipated. Instead, policies P3/P4 may carry the constraint "no discretionary buy of $i$ within 2 months after a loss sale of $i$" (plan §0.4).

**The simulator always uses the exact offline state.** The gap between $\tilde D_t$ and $D$ is logged per path as a diagnostic.

## 6. Results to prove or check

**Proposition 1 (properties of the scale).**
- $S$ is continuous, piecewise linear, non-decreasing and **convex**, with $S(0)=0$.
- Marginal rates are non-decreasing: 0.19 → 0.30.
- Hence $0.19\,B \le S(B) \le 0.30\,B$.

*Proof sketch*: convexity follows because a piecewise-linear function with non-decreasing slopes is convex. The bounds follow from $S(0)=0$ and the slope bounds. ∎ (Numerically spot-checked; a full property test comes in the implementation batch.)

**Proposition 2 (the two-month rule is timing-only for the base).**
- *Assumptions*:
  - attachments are created and released by the rules of §3 (any O1–O3 variant)
  - the portfolio is fully liquidated at $T$
  - no carryforward expires
- *Claim*: then $\sum_y G_y = \sum_{\text{sales}} R$, i.e., total recognized results equal total economic results.
- *Proof sketch*:
  - Each deferral subtracts $D(s)$ from one year and attaches exactly $D(s)$ to units.
  - Attachments are conserved under chaining.
  - At terminal liquidation every sale is definitive, so all attachments are released.
  - Summing over years, every $D(s)$ is cancelled. ∎
- **Corollary (not timing-only for tax).** The *tax* can still differ, for two reasons:
  - (i) $S$ is nonlinear and applies year by year
  - (ii) carryforwards expire after 4 years

  *Counterexample*: year 1 has a gain of 1,000 and a loss of 1,000 that is deferred by the rule. Year 1 base = 1,000, so the tax is 190. The loss is released in year 6, and there are no gains in years 6–10, so it carries forward and expires unused after year 10. Total tax = 190 vs. 0 without the rule. Even without expiry, a release into a year taxed at a different marginal rate changes the tax.

**Property tests to implement**:
- cash conservation
- lot quantities ≥ 0 and FIFO order preserved
- Proposition 2's invariant on random trade sequences (hypothesis)
- tax non-decreasing in any single sale's proceeds, with other trades fixed
- deferral = 0 when no homogeneous purchase falls in $W(s)$

## 7. Hand-computed cases (acceptance tests)

Fee $F=€1$ per regular order (€0 for plan buys where noted). All numbers were computed with exact rational arithmetic.

| # | Setup | Expected |
|---|---|---|
| C1 | Buy 10 @ 100 (+F); later sell 10 @ 120 (−F); no window purchases | Gain = 1199 − 1001 = **198.00**; tax (only income) = **37.62** |
| C2 | FIFO partial: lot A 10 @ 100, lot B 10 @ 150 (each +F); sell 15 @ 130 (−F); no window purchases | $v=1949/15$. Lot A **+298.33**, lot B (5 units) **−100.83**, net **+197.50**. The rule does not apply (no window purchases). |
| C3 | Posterior repurchase: buy 10 @ 100 (+F) 2 Jan; sell 10 @ 80 (−F) 2 Jun; buy 4 @ 82 (+F) 15 Jul; sell those 4 @ 90 (−F) 2 Nov, with no purchases 2 Sep–2 Jan | Loss −202.00; deferred 4 × (−20.2) = **−80.80**; recognized at the June sale **−121.20**. November sale: gain +30.00, plus release −80.80, giving **−50.80**. Year total −172.00 = economic −202 + 30 ✔ (Prop. 2) |
| C4 | Exception: hold 0 on 1 Mar; single purchase 10 @ 100 on 15 Mar; sell 6 @ 90 on 1 Apr | $H^+=4$, $B^{pre}=4$, but the exception applies, so $n^{pre}=0$ and the **loss is recognized in full** |
| C5 | Prior repurchase: lot A 10 @ 100 held > 2m; buy 5 @ 90 (+F) one month before; sell 10 @ 85 (−F), consuming lot A by FIFO | Loss −152.00. $H^+=5$, $B^{pre}=5$, so $n^{pre}=5$: deferred **−76.00**, recognized **−76.00**. Attached to the 5 new units. |
| C6 | Plan interaction: monthly plan buys of ETF $i$ (F_plan = 0); sell all prior lots of $i$ at a loss mid-month | Plan buys fall in both windows, so $n=\min(Q^-,\ n^{pre}+n^{post})$ (O1-a): **the loss is deferred for as many units as the window repurchases**. It is fully deferred only if those purchases reach $Q^-$. *Amended 2026-11-20 (batch 5b(c2)):* the approved text said "the whole loss is deferred" without this size condition. Example: 10 units sold, four 1-unit plan buys in the window → 4/10 deferred. |
| C7 | Year boundary: sell at a loss 15 Dec y; buy 20 Jan y+1 | The year-$y$ result excludes the deferred part. Known before 30 Jun y+1, so the offline computation is exact. |
| C8 | Carryforward: G = −1000 (Y1), +600 (Y2), +600 (Y3) | Base Y2 = 0 (400 left); base Y3 = **200**; tax Y3 = **38.00** |
| C9 | Scale | $S(60{,}000) = 1{,}140 + 44{,}000(0.21) + 10{,}000(0.23) = $ **12,680.00** (matches the BOE cumulative column) |
| C10 | Expiry counterexample (Prop. 2 corollary) | As in §6: tax 190 with the rule vs. 0 without |

C4 and C6 will get exact amounts in the test batch. C3 also tests chaining when a purchase is added inside $W$(2 Nov).

## 8. Decisions requested

1. Approve the **scope table** in §1. The main exclusion is corporate actions beyond splits.
2. Approve the **primary interpretations O1-a, O2-a, O3-a**, with the alternatives run as sensitivity checks.
3. Approve the **art. 49 ordering assumption** in §4. It doesn't bind under R3, but is needed for R1.
4. Approve the **online provisional state** in §5: scheduled plan buys anticipated, plus an optional no-rebuy constraint in P3/P4.

**Study more deeply** 📚: AEAT *Manual IRPF*, chapter 11 (gains and losses) and the chapter on integration and offsetting, including its worked examples. These are the authoritative reading of art. 33.5.f and art. 49.
