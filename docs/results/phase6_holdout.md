# Phase 6(h4h): the final holdout, 2023-10..2026-09 — results note

> Spec: `docs/math/diagnostics.md` §7, prereg §7, `evaluation.md` §10. Freeze: `config/holdout_freeze.yaml` (`6078cf6`, code frozen at `09e0213`). Run: `scripts/phase6/holdout_h.py`, outputs in `experiments/phase6/holdout/` (`8aa54e0`).
> **Status: descriptive.** Prereg §7 fixed this before any holdout byte was read. The holdout is one 36-month path: it cannot estimate a 10-year CE, so there are no bands and no test of H4 or H5 here.

## 1. What was run, and the integrity checks

**Procedure.**
1. **Guard batches**, committed first: the guard flag `open_holdout` (`d2625b1`), the forecasts and Layer A code (`915e5ee`), and the Layer C run (`09e0213`).
2. **Smoke run** on 2020-10..2023-09, which is 𝓔 data, with H not opened and nothing logged:
   - all 2,156 refitted forecast rows reproduced Phase 3 to 1e-10;
   - all 50 Layer C units ran.
3. **Freeze committed** (`6078cf6`).
4. **The one run**, at 2026-12-14 09:50 UTC, opened through the flag. `experiments/holdout_access.log` has two lines with the same reason (the panel read and the daily read). There was one opening.

**Checks passed.**
- **Refit rule reproduced:** the 2023 refit reproduced all 392 committed Phase 3 rows of 2023-01..08 to 1e-10 before any holdout number was formed.
- **Target QPs solved:** the maximum Frank–Wolfe gap of the holdout target QPs is 2e-17.
- **No zero-wealth violation:** none on any policy or C₀.
- **Logged before reading:** 22 rows were appended to `experiments/log.csv` before the summary was written. The commit message of `8aa54e0` says 25; the correct count is 22 (3 Layer A rows, 15 Layer C rows, 4 TC rows).

**Unchanged on 𝓗.** The model (M5), the refit rule, P3 δ = 0.25, P4 (5, 0, no-rebuy, 20 s), the primary configuration (γ = 5, a = €100, S1 spreads, €1 orders, plan fee 0, tax on), and the C₀ grid. Every policy is reported at every C₀; nothing was selected.

## 2. Layer A on 𝓗 (36 months × 49 industries)

| | mean IC | NW s.e. | t | R²_oos vs M0 |
|---|---|---|---|---|
| M5 (LightGBM) | 0.013 | 0.031 | 0.44 | −0.44% |
| M3 (ridge) | 0.036 | 0.032 | 1.11 | +0.15% |
| *Phase 3 on 𝒪 (284 months), for reference:* M5 / M3 | 0.020 / 0.025 | 0.014 | 1.37 / 1.74 | −0.19% / −0.16% |

- **DM, M5 vs ridge** (pre-registered direction: M5 has lower loss).
  - On 𝓗, M5 has the higher monthly MSE: t = −3.92, so the one-sided p ≈ 1.00.
  - The difference is small in level, 1.9e-5 per month in squared demeaned return.
  - With T = 36 and NW standard errors, the t is nominal.
- **Reading:** neither model's IC is distinguishable from 0 on 36 months. M5 again does not beat ridge, and here it is worse. This agrees with Phase 3, where H1 for M5 and H2 were not rejected.

## 3. Layer C: the realized 36-month path

All values are after tax at T, in EUR. The money paid in is C₀ + 36 × €100.

**Final wealth W_T** (Δ vs P0 in brackets):

| C₀ | paid | P0 | P1 | P2 | P3 | P4 (expl.) |
|---|---|---|---|---|---|---|
| 50 | 3,650 | 4,536 | 4,003 (−533) | 4,593 (+57) | 4,564 (+28) | 4,695 (+159) |
| 1,000 | 4,600 | 6,035 | 5,372 (−663) | 6,003 (−32) | 5,953 (−82) | 6,146 (+111) |
| 10,000 | 13,600 | 20,194 | 18,413 (−1,781) | 19,508 (−686) | 18,684 (−1,510) | 19,135 (−1,059) |
| 50,000 | 53,600 | 82,688 | 76,073 (−6,615) | 77,872 (−4,816) | 74,966 (−7,722) | 74,832 (−7,856) |

**Ranges over the C₀ grid:**

| | TWR / yr | MDD | fees | spread | taxes |
|---|---|---|---|---|---|
| P0 | 16.2–17.4% | 16.2% | 2 | 2–27 | 208–7,580 |
| P1 | 3.0–12.8% | 10.5–11.0% | 420–428 | 48–1,906 | 83–5,601 |
| P2 | 13.8–16.7% | 7.2–12.0% | 13–23 | 9–141 | 221–6,300 |
| P3 | 12.3–16.4% | 7.1–15.0% | 27–37 | 9–426 | 214–5,371 |
| P4 | 12.3–17.7% | 5.3–12.4% | 6–38 | 9–293 | 234–5,492 |

- **Wealth:** P0 has the highest W_T at every C₀ ≥ 1,000, except P4 at 1,000 and 5,000. At C₀ ≤ 500, P2 and P3 end slightly above P0 (by up to €57), and P4 does at C₀ = 50 and 100 (by up to €159).
  - The active policies' shortfall grows with C₀.
  - P1 trails P0 at every C₀, because about 425 orders cost €1 each.
- **H5 direction (P3 − P1):** +€561 at 50, +€581 at 1,000, +€271 at 10,000, −€1,107 at 50,000.
- **Drawdown:** every active policy had a smaller maximum drawdown than P0, which lost 16.2%. This is one path.
- **TC vs cap weights** (target 0.17):
  - P1 ≈ 0.17
  - P2: 0.11 at C₀ = 50, falling to 0.02 at 50,000
  - P3: 0.06–0.11
  - P4: 0.05–0.12
  - Against min-variance (target 0.49): P2 0.12–0.27, P3 0.17–0.26.
  - These are higher than on the realized 𝓔 path (P2/P3 median ≈ 0.004–0.008), but still a fraction of the target's.

## 4. What these results do and do not justify

**They justify:**
- **The frozen procedure ran once on unseen data, as pre-registered.** The forecasts came from the frozen refit rule, verified by exact reproduction. No parameter, model or policy was chosen after reading 𝓗.
- **A consistency statement.** On 𝓗, as on 𝓔:
  - the M5 forecast shows no detectable cross-sectional skill;
  - the passive market policy P0 ends with the most wealth at the capital levels that matter for the CE comparison (C₀ ≥ 1,000);
  - P1's fixed fees cost it a large share of the gap at small C₀.
  - The out-of-sample period does not contradict the confirmatory conclusions (H4 not rejected; H5 rejected only at C₀ ≤ 10k).

**They do not justify:**
- **Any CE statement, band or test.** This is one 36-month path; a 10-year CE cannot be estimated from it, so H4 and H5 are not re-tested here.
- **Reading the small-C₀ gains of P2–P4 over P0 (≤ €159) or their smaller drawdowns as skill.** These are single-path outcomes of a period in which P0 had a 16% drawdown. The Layer A ICs give no support for signal.
- **Any claim that M5 is worse than ridge in general.** The DM t of −3.9 is nominal on 36 months, and the pre-registered test was one-sided in the other direction.
- **Choosing a policy from this table.** Prereg §7 forbids it, and none was chosen.

## 5. Disclosures

- **Wrong row count in a commit message:** `8aa54e0` says 25 log rows; the correct number is 22 (§1).
- **Two earlier scripts changed before the freeze, with no change in their outputs:**
  - `precompute_targets.compute_targets` was extracted; a test shows it reproduces the committed targets to 1e-12.
  - `realized_e.WINDOWS` gained an empty `"H"` entry.
- **P0 cash share:** the h4 caveat on P0's cash share applies here unchanged; nothing in this note uses it.
- **Status of 𝓗:** it is now spent. Any later analysis on it is exploratory and has to be labelled so.
