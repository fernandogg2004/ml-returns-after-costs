# Phase 7: the live paper record

> Status: **approved 2026-12-14**: §9 decisions 1–5 (data-availability timing only; 60 accounts; `live-record` branch; raw vintages committed there; scheduled downloads from French, ECB and FRED by the Action; first origin 2026-10 subject to condition (ii)). RESEARCH_PLAN.md §10, D-012. No code before approval. Decisions requested in §9.

## 0. Purpose and what it can and cannot show

**Purpose.** Each month, the frozen pipeline records, with a timestamp it cannot fake, the holdings each policy *would choose* for the coming month, before the returns of that month are available to it. Over time this builds out-of-sample evidence that did not exist when anything was specified. The holdout 𝓗 is spent (`phase6_holdout.md`), so this is the only source of new confirmatory-grade data.

**It can show:** whether the frozen pipeline's behaviour (forecast IC, turnover, orders, cost and tax drag, wealth paths) continues outside every sample used so far; whether its execution assumptions run without failure on real calendar data.

**It cannot show (for years):** a significant Δ. One month adds one observation of each path (§6). Nothing in it is advice: no "recommended" wording (D-012), no ranking.

## 1. Frozen objects

| Object | Value | Source |
|---|---|---|
| Code | the holdout freeze `code_commit` 09e0213, plus only the new live-record modules (§7); no change to `src/project/{features,models,risk,policies,simulator,frictions}` | `config/holdout_freeze.yaml` |
| Forecast model | M5 (LightGBM), with M0 and M3 recorded alongside | freeze `forecasts` |
| Refit rule | per test year $y$: train 1970-01 … $(y-6)$-11, validation $(y-5)$-01 … $(y-1)$-11, purge one month each side; deterministic, one thread | freeze `refit_rule`; D-005 |
| Risk | Ledoit–Wolf, 60 EUR months (D-007) | freeze |
| Policies | P0–P4; P3 δ = 0.25; P4 K = 5, P_min = 0, no-rebuy, 20-s limit (exploratory, D-008) | freeze `policies` |
| Frictions | primary configuration R0: F = €1, F_plan = 0, S1 half-spreads, tax on, two-month rule on | freeze; `config/frictions.yaml` |

**Modeling assumption L1.** Frictions stay at their frozen values. A change detected by the monitoring of `model_validation.md` §7 (fees, brackets, plan eligibility) is logged as a deviation and reported **alongside**, never silently applied to the primary record.

## 2. Timing and information set (the central point)

Notation: $m$ is a calendar month; $P(m)$ the real date at which the French Data Library first publishes month $m$ (S1–S3); $\tau$ the run date.

**Empirical fact (to verify at implementation, rule 8).** On 2026-11-19 the library's last month was 2026-09, so $P(m)-\text{end}(m)$ was at most 7 weeks; the library updates roughly monthly. The exact lag varies and is recorded at each run.

**Record $r_m$** (decision origin $m$, target month $m+1$):
- **Trigger.** The first run with $\tau \ge P(m)$. It uses the data vintage downloaded at $\tau$, restricted to months $\le m$ (ECB and FRED likewise to dates $\le$ end of $m$), so $\mathcal F_m$ is exactly the information set of `data_layer.md` §2.
- **Content.** For each policy, $C_0$ and γ (§4): the forecast vector, $w^*$, the orders the policy would place on the plan and execution days of $m+1$, and the post-trade holdings, cash and lot state.
- **Commit.** Appended to the record and committed with the run timestamp before the run ends.

**Proposition 1 (no look-ahead by construction).** If (i) the code is frozen as in §1, (ii) $r_m$ is committed at $\tau_m < P(m+1)$, and (iii) every input of $r_m$ is dated $\le m$, then no return of month $m+1$, nor any later one, can influence $r_m$.
*Proof.* By (iii) the inputs contain no data dated after $m$. By (i) no human choice enters between inputs and output. Month $m+1$ returns first exist in the source at $P(m+1) > \tau_m$, by (ii), so they cannot be in the vintage either. ∎

Condition (ii) is checked automatically: the scoring step refuses a record whose commit time is not before the first vintage containing $m+1$ (the manifest gives both).

**What it does not give: real-time implementability.** At $\tau_m$, month $m+1$ is already partly or wholly over in calendar time (the publication lag is 3–7 weeks). An investor using this pipeline could not have traded on $r_m$ at the start of $m+1$. The record is therefore **prospective with respect to data availability, not calendar-tradable.**
- A truly tradable version would forecast two months ahead (origin $m$, target $m+2$). The frozen M5 is a one-month-ahead model, and changing the horizon would be a new model.
- Option T (§9, decision 1) runs that version as an *additional, exploratory* record, applying the frozen one-month model to the $m+2$ return. That is a mis-specified use, reported as such.

**Data revisions.** The French library revises past months between vintages (CRSP updates). Each record uses its own run-date vintage: that is what a real-time user would have. The scoring step reports any revision of past returns above 1 bp (`model_validation.md` §7).

**Data source amendment (D-013, 2026-12-14, approved: "Use a FRED API key").** From GitHub's runners FRED's `fredgraph.csv` timed out on every attempt, while S1–S4 downloaded. Live vintages therefore take S5 (the same four series, `GS10`, `TB3MS`, `BAA`, `AAA`) from the FRED API, `fred/series/observations` with `file_type=json` and no frequency aggregation or unit change (`config/data_sources_live.yaml`). The key comes from the GitHub secret `FRED_API_KEY`; it is appended to the request only and never stored or printed. Before the first live run, `scripts/live/fred_parity.py` must find the API values identical (≤ 10⁻¹²) to the 2026-11-19 snapshot's on every common month, with the same missing months; the run task refuses to start without `FRED_PARITY_PASSED`. S1–S4 and the 2026-11-19 snapshot are unchanged. *This product uses the FRED API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.*

## 3. Live accounts and scoring

**Account state.** For each (policy, $C_0$, γ) one simulated account starts at the first live origin $m_0$ with wealth $C_0$, contribution €100 per month, and empty lots. It is updated with the simulator's event chronology (`simulator.md`), using the actual daily returns of $m+1$ once they are published, i.e. at the run for $r_{m+1}$.
- The record therefore alternates two steps for month $m+1$: *decide* (at $\tau_m$, holdings committed) and *settle* (at $\tau_{m+1}$, realized returns, FX, fees, spread and any tax applied to the committed holdings).
- Settlement uses the vintage of $\tau_{m+1}$ for month $m+1$ only. Later revisions of $m+1$ are reported, never applied retroactively.
- **Committed orders (amendment 2026-12-14, approved: "Yes, implement it").** Each decide entry also commits every account's orders for $m+1$ (plan, regular buys, sales) and, for P4, the solver's report (status, objective, dual bound, seconds, fallback) and the runner's CPU model. Account state is rebuilt by replaying the frozen simulator, with two rules:
  - **P4** applies its committed orders and never solves an earlier month again. *Reason:* its 20-s limit counts wall-clock time, so the answer depends on the machine and its load (§5); re-solving could make a P4 account drift from what was committed. "P4 in the live record" therefore means the orders the frozen code chose on the runner at $\tau_m$.
  - **P0–P3** are recomputed and must equal the committed orders to $10^{-8}$; otherwise the run stops. This repeats the causality check of Proposition 1 on every run.

**Scoring (descriptive).** For each account: monthly time-weighted return, cumulative after-tax liquidation value, orders, turnover, fees, spread cost, tax paid; the M5 and M3 monthly rank IC of the forecast. Each is a single path.

## 4. Scope

- **Capital** $C_0 \in \{€50, €500, €5{,}000, €50{,}000\}$ (plan §10).
- **Risk profiles** γ ∈ {2, 5, 10} (preregistration §5), γ = 5 primary. P3 and P4 use the frozen γ = 5 calibration at every γ, as in the secondary scenarios `g2`, `g10`.
- **Policies** P0–P4, so 4 × 3 × 5 = 60 accounts.
- **Cost check.** About 12 P4 MIQP solves per month at ≤ 20 s each, plus one LightGBM refit per year: minutes per run on a GitHub-hosted runner.

## 5. Platform equivalence

The pipeline was validated on Windows; the Action runs on Linux.
- **Acceptance test:** before the first live record, the Action re-runs origin 2026-08 from the committed snapshot. Its forecasts must match the holdout run's to 1e-8, and its P0–P3 holdings to 1e-8 (P4 within the solver's gap).
- **Result (2026-12-14).** Forecasts, w\*, Σ and P0–P3 holdings matched to ≤ 3·10⁻¹⁷. P4's holdings differed by up to 8,890 units. The solver audit (`scripts/live/p4_diag.py`, both machines, each problem solved twice) traced it to the wall-clock limit:
  - the limit binds in 9 of 12 solves on Windows and 11 of 12 on the Linux runner (AMD EPYC 9V74), with relative gaps up to about 30%;
  - repeated solves on one machine returned the same holdings in all 24 pairs (observed, not guaranteed);
  - across machines 8 of 12 accounts agreed to about 10⁻⁸ in objective; 4 differed, Linux always lower, by 2.5·10⁻⁷ to 1.7·10⁻⁴ of wealth in the one-month objective.
  - *Consequence:* P4 is not recomputable across machines, so the record commits its orders (§3). This is the reading the acceptance test already allowed ("P4 within the solver's gap"); no tolerance was widened.
- **If it fails:** stop and report. No tolerance is widened without approval.

## 6. When could the record be informative? (power)

**Approximation P.** For the realized monthly return difference $d_t$ between two accounts, with mean $\delta$ and long-run s.d. $\sigma_d$, a two-sided 5% test with power 0.8 needs about
$$T \approx \left(\frac{(1.96+0.84)\,\sigma_d}{\delta}\right)^2$$
months. This assumes stationarity, a HAC variance, and $T$ large enough for the normal approximation.
- $\sigma_d$ and the effect sizes $\delta$ will be taken from the realized-path runs on 𝓔 (`phase6_diagnostics_e.md`) and reported in the first results note before any live month is scored.
- **Planning statement, not a result.** At effect sizes of the order seen in Layer C, this is likely to be a decade or more. The record stays descriptive until $T$ reaches the computed value. No interim test is run without a new registered amendment.

## 7. Implementation outline (batches after approval)

- **(l1) Vintage fetcher.** Downloads S1–S5 into `data/raw/live/<run date>/` with a manifest (URL, time, bytes, SHA-256). It is the only module allowed network access, it is never called by tests, and it returns the last complete month per source.
- **(l2) Record builder.** Builds $\mathcal F_m$ from a vintage, using the frozen panel, feature, forecast, risk and policy code. It decides for every account and appends to `live/record.jsonl` (append-only; one line per account per origin; the hash of the previous line in each line, so any rewrite breaks the chain).
- **(l3) Settler and scorer.** Settles month $m+1$, checks Proposition 1's condition (ii) from commit times and manifests, and writes `live/scores.csv` and the revision report.
- **(l4) The workflow.** `.github/workflows/live.yml` runs on a schedule (daily at 06:00 UTC, exiting quickly when no new month is published) and on manual dispatch. It runs l1–l3 and commits to the record branch (§9, decision 3). Its permissions are limited to `contents: write` on that branch.
- **(l5) Platform equivalence test (§5)**, then the first live record.
- **(l6) Dashboard page "Live record"**, descriptive, using the same no-recommendation rules.
- **Tests (no network):** fixture vintages with a planted publication lag check that a record never reads a month after its origin. They also check the hash chain, idempotence (a rerun with no new month changes nothing), and settlement against hand-computed cases.

## 8. Anti-leakage checklist mapping

| Item | How it is met |
|---|---|
| Universe and tradability as of the decision date | 49 industries fixed; ETF mapping from `frictions.yaml` as frozen |
| Fundamentals lagged | the same `features` code as Phases 2–6 |
| Month-$t$ normalization | the same |
| No realized future quantity in a forecast | Proposition 1; automatic condition (ii) check |
| Hyperparameters from pre-test data | the frozen yearly refit rule only |
| Event chronology | simulator unchanged |
| Holdout | spent; not reopened (live months are all after 2026-09) |

## 9. Decisions requested

1. **Timing.** Approve the data-availability definition of §2: one-month-ahead, record committed before the outcome is published, labelled "not calendar-tradable".
   - Option T would add an exploratory two-month-ahead record.
   - Recommended: §2 only. Option T uses the model outside its specification.
2. **Scope.** Approve 60 accounts: 4 capital levels × γ ∈ {2, 5, 10} × P0–P4, with γ = 5 primary. The alternative is γ = 5 only, giving 20 accounts.
3. **Where the record lives.** Recommended: a separate branch `live-record` in the same private repository, written only by the Action. This keeps `master`'s reviewed history free of bot commits. The alternative is bot commits to `master`.
4. **Raw data retention.** The French library keeps only its current vintage, so a vintage that is not stored cannot be re-downloaded.
   - Recommended: commit each run's raw files (a few MB) to the `live-record` branch of the private repository, so every record can be reproduced.
   - The alternative is to store hashes only, with the files kept as Action artifacts for 90 days.
   - Either choice means scheduled downloads from the French library, ECB and FRED, run by GitHub's servers, which needs approval.
5. **First live origin.** The earliest origin not in the snapshot is $m_0$ = 2026-10. Its record would be made when the library publishes October 2026, which is probably already the case. Is $m_0$ = 2026-10 approved, given that condition (ii) of Proposition 1 must hold when it is run? If November 2026 is already published by then, origin 2026-10 fails condition (ii) and is marked "late". The record then starts at the first origin that passes.
