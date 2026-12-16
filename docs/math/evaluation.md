# Phase 6 — Evaluation of the policies (Layer C): specification

> Status: **approved 2026-11-20**, including all eight decisions in §12. Implementation in the batches of §13.
> Binding sources: `docs/preregistration.md` §5–§8, `RESEARCH_PLAN.md` §9, and deviations D-001…D-008.
> D-008 replaced the confirmatory families: H4 = {P2, P3} vs P0, H5 = {P3} vs P1. Where this document makes a pre-registered rule concrete it says so, and anything that would change one is listed in §12.

## 1. Estimands

**Primary configuration** (prereg §5):
- γ = 5, a = €100/month, horizon H = 120 months
- F = €1, F_plan = €0, plan day 2
- spread S1, tax on (current law, readings O1-a/O2-a/O3-a)
- forecasts from model M5 (LightGBM), $\hat\Sigma$ per D-007

For a policy $j$ and initial capital $C_0$ on the grid $\mathcal C=\{50,100,250,500,1{,}000,2{,}500,5{,}000,10{,}000,25{,}000,50{,}000\}$ (€):
$$CE_\gamma^{j}(C_0)=U_\gamma^{-1}\big(\mathbb E[U_\gamma(W^{j}_{T})]\big),\qquad U_\gamma(W)=\frac{W^{1-\gamma}}{1-\gamma},$$
- $W_T$ is **after-tax liquidated** terminal wealth.
- The expectation is over the **joint law of monthly bundles** (daily returns, forecasts and risk forecasts of a month), resampled as in §4.

| Family | Estimand | Status |
|---|---|---|
| **H4** | $\Delta_j(C_0)=CE^{j}_5(C_0)-CE^{P0}_5(C_0)$ for $j\in\{P2,P3\}$ | confirmatory (D-008) |
| **H5** | $CE^{P3}_5(C_0)-CE^{P1}_5(C_0)$ | confirmatory (D-008) |
| P4 | $\Delta_{P4}(C_0)$ at $C_0\in\{1{,}000,10{,}000,50{,}000\}$ | exploratory (§8a of `policies.md`) |
| VOI | $\Delta^{ML}_j=CE(P_j,\text{M5})-CE(P_j,\text{M0})$, for $j\in\{P1,P2,P3\}$ | secondary (`policies.md` §7) |
| others | §7 | secondary, nominal bands |

- **Also reported:** $\Delta/C_0$ (prereg) and $\Delta/(C_0+Ha)$ (relative to total money paid in).
- **Not compared:** wealth differences are not averaged and compared, because $\mathbb E[W^A-W^P]\ne\Delta$ when $\gamma>0$ (plan §9.3).

## 2. Data blocks and bundles

- **Bundle of month $m$:**
  - the daily EUR returns of month $m$ (49 industries and `_MKT`)
  - $w^*$ and $\hat\Sigma$ from origin $m-1$ (`experiments/phase5/targets.parquet`)
  - $\hat\mu$ from origin $m-1$ (for P4)
  - Forecast origins run from 2000-01 to 2023-08, so bundles exist for the months **2000-02 to 2023-09**.
- **Blocks, partitioned by bundle month:**
  - $\mathcal K$ = 2000-02 … 2011-12: 143 months, for calibration (§6)
  - $\mathcal E$ = 2012-01 … 2023-09: 141 months, for evaluation (prereg)
  - The holdout $\mathcal H$ (2023-10 to 2026-09) is not read before the final step (§10).
  - *Concretization:* the prereg describes $\mathcal K$ as "144 months of OOS forecasts", which counts the 144 **origins** 2000-01…2011-12. Partitioning by bundle month makes $\mathcal K$ 143 months and keeps $\mathcal K$ and $\mathcal E$ disjoint.
- **Daily data** is read only through `guard_daily` (the holdout guard).

## 3. Certainty equivalent: computation and the zero-wealth rule

- **Formula.** $\widehat{CE}=\big(\tfrac1M\sum_m W_m^{1-\gamma}\big)^{1/(1-\gamma)}$, computed as $\exp\!\big(\tfrac{1}{1-\gamma}\,\mathrm{LSE}_m((1-\gamma)\log W_m)-\tfrac{\log M}{1-\gamma}\big)$ (log-sum-exp) to avoid overflow. The formula is invariant to the money unit: CE is homogeneous of degree 1 in $W$.
- **Lemma 1 (one non-positive path forces CE = 0).** For $\gamma>1$, if $W_m\le0$ on any path $m$, then $\mathbb E_M[U_\gamma(W)]=-\infty$ and $\widehat{CE}=0$.
  - *Proof.* $U_\gamma(W)\to-\infty$ as $W\downarrow0$ when $\gamma>1$; extend by $U_\gamma(W)=-\infty$ for $W\le0$. ∎
  - **Rule:** this is a consequence of the pre-registered utility, not a choice. Every path with $W_T\le0$ is counted and reported (`run_path` flags it), and the CE is computed as the formula dictates. With $\gamma=2$ and $10$ the same rule applies.
- **Monte Carlo error.** $\widehat{CE}$ is a smooth function of a mean, so its MC standard error follows from the delta method. It is reported for each point estimate, and also enters the outer bootstrap (§4).

## 4. Two-level stationary bootstrap (prereg §5, made concrete)

- **Resampling unit:** one bundle-month. Whole months are kept together, so cross-sectional dependence and the pairing of forecasts with returns are preserved.
- **Indices:** the stationary bootstrap of Politis & Romano (1994), using the existing `evaluation.bootstrap.stationary_indices` (circular, geometric block lengths).
- **Mean block length (rule; this concretizes the prereg's "Politis–White on 𝒦"):**
  - Compute the Politis–White (2004) automatic block length, with the Patton–Politis–White (2009) correction, for the stationary bootstrap on two monthly series over $\mathcal K$:
    - (i) the market EUR return
    - (ii) the return of the M5 $w^*_{\gamma=5}$ portfolio minus the market
  - Use the larger of the two, rounded to the nearest integer and at least 1.
  - *Reason:* (ii) carries the active return that drives Δ, and the larger value is the conservative choice.
- **Inner level:** from a history $h$ (the actual $\mathcal E$, or a pseudo-history), draw $M$ index paths of length $H$. **Every policy and every $C_0$ runs on the same $M$ paths** (common random numbers). This gives $\widehat\Delta_j(C_0;h)$ for the whole grid at once.
- **Outer level:** draw $B$ pseudo-histories $\mathcal E^{*b}$ of length 141 from $\mathcal E$ by the same stationary bootstrap. For each, run fresh inner paths, giving $\widehat\Delta^{*b}_j(C_0)$.
- **Point estimate:** $\widehat\Delta_j(C_0)$ on the actual $\mathcal E$, with $M_0=2{,}000$ inner paths so its MC error is small relative to the bands.
- **Budget (prereg):**
  - P0–P3: $B=500$, $M=200$
  - P4: $B=M=20$ at 3 values of $C_0$ (D-008)
- **Seeds:** a single `SeedSequence(20261120)` spawns one child per outer replicate and one for the point estimate. Paths depend only on their seed, so results don't depend on parallel scheduling.
- **Compute gate (proposed rule, fixed now):**
  - Measured at full size (synthetic, N = 49): about 0.21 s (P2), 0.92 s (P3) and 1.45 s (P1) per 120-month path, and negligible for P0. That is roughly 2.6 s per path and $C_0$ for the confirmatory set, so about 30 CPU-days, or about 2.5 days on 12 cores.
  - If the projected wall time of the **confirmatory** runs on 12 cores exceeds 7 days after the code is profiled, $B$ is reduced to 250. This is logged automatically as a deviation under this rule.
- **Variance reduction from CRN** (plan §9.3): on 20 outer replicates, also estimate $\widehat\Delta$ with independent path sets for A and P, and report the ratio of variances.
- **Assumption** (*modeling assumption*, not a theorem here): bootstrap consistency for $\widehat\Delta$. The stationary bootstrap is consistent for smooth functionals of means under mixing (Politis & Romano 1994). $\widehat\Delta$ is a complicated path functional of the resampled months, so validity is **checked by simulation** (§9), not claimed.
- **Caveat (prereg):** 120-month paths come from a 141-month history, so the bands are expected to be wide. A wide band is a finding.

## 5. Bands, tests and break-even (prereg §5–6; Montiel Olea & Plagborg-Møller 2019)

- **Standard error:** for each comparison $j$ and $C\in\mathcal C$, $\hat\sigma_j(C)=\operatorname{sd}_b\,\widehat\Delta^{*b}_j(C)$.
- **Sup-t band:**
$$\widehat\Delta_j(C)\pm\hat c_j\,\hat\sigma_j(C),\qquad \hat c_j=q_{1-\alpha_j}\Big(\max_{C\in\mathcal C}\frac{|\widehat\Delta^{*b}_j(C)-\widehat\Delta_j(C)|}{\hat\sigma_j(C)}\Big),$$
  with $\alpha_j=0.05/2$ for each policy in H4, and $\alpha=0.05$ for H5.
- **Confirmatory reading:** a grid point where the band lies entirely above (below) 0 is a simultaneous-level rejection of $\Delta_j(C)=0$ in favour of $>0$ ($<0$). No equivalence claims are made (prereg §6).
- **Break-even sets:** $\{\ell_j\ge0\}\subseteq\mathcal B_j\subseteq\{u_j\ge0\}$ on the grid only, where $\ell_j$ and $u_j$ are the lower and upper band.
- **Crossings:** report the proportion of outer replicates with 0, 1 or ≥2 sign changes of $\widehat\Delta^{*b}_j$ along the grid. This is **not** a posterior probability (plan §1.3).
- **Degenerate case:** if $\hat\sigma_j(C)=0$ (for example, two policies that coincide at some $C$), that grid point is excluded from the max, and this is reported.

## 6. Calibration on 𝒦 (prereg §7; before anything in Layer C touches 𝓔)

- **P3:** choose δ from {0.005, 0.01, 0.02, 0.05, 0.10, 0.25}, maximizing $\widehat{CE}_5$ at $C_0=1{,}000$ on $M_{\mathcal K}=500$ inner paths from the actual $\mathcal K$, with the same paths for every δ.
- **P4:** choose from the 12 configurations, on $M=20$ paths (D-008), with the same paths.
- **Ties** (CE difference smaller than 2 MC standard errors of the paired difference) are broken toward **less trading**: the larger δ for P3; for P4, the smaller $K$, then the larger $P_{\min}$, then no-rebuy on.
- **Logging:** every configuration's $\widehat{CE}$ is logged as `purpose = calibration` **before** it is inspected. The number of configurations tried enters the deflated-Sharpe count (§8).
- **Fixed afterwards:** the chosen parameters are frozen in `config/experiments/phase6_selected.yaml` and committed before any run on $\mathcal E$.

### 6.1 Calibration on 𝒦 made concrete (addendum 2026-11-24, before any calibration run)

This section only makes §6 concrete. Nothing in §6 changes. The Layer-C forecast model is already fixed: M5, by the pre-registered rule of prereg §7 (`docs/results/phase3_return_forecasting.md` §3).

**Setting.**
- Primary configuration (§1): γ = 5, a = €100, H = 120, F = €1, F_plan = €0, plan day 2, spread S1, tax on, M5, TERs from `ter_map`.
- $C_0=€1{,}000$ (prereg §10.5).
- Block $\mathcal K$ (143 bundle months), loaded with `load_store("K")`.

**Block length.**
- The §4 rule on $\mathcal K$, with the default $K_N$ (Patton's code).
- The np-package $K_N$ value is computed and logged as a sensitivity only, and is not used.

**Paths.**
- New root seed 20261125. Its two children are P3 and P4.
- P3: $M_{\mathcal K}=500$ stationary-bootstrap paths of 120 months, drawn from the actual $\mathcal K$ (the harness point-estimate draw).
  - All 6 δ values run on **identical** index paths.
  - P2 runs on the same paths as a reference. It is the δ → ∞ limit (§5 of `policies.md`) and not a candidate.
- P4: 20 paths from the second child, shared by all 12 configurations.

**Paired standard error for the tie rule** (*approximation*: delta method).
- Write $u_m=W_m^{1-\gamma}$ and $\bar u=\frac1M\sum_m u_m$, so that $CE=\bar u^{1/(1-\gamma)}$ and $\partial CE/\partial\bar u = CE/((1-\gamma)\bar u)$.
- For two configurations $a,b$ on the same paths:
$$\widehat{\operatorname{se}}\big(\widehat{CE}_a-\widehat{CE}_b\big)=\frac{1}{|1-\gamma|\sqrt M}\operatorname{sd}_m\!\Big(CE_a\,\frac{u_{a,m}}{\bar u_a}-CE_b\,\frac{u_{b,m}}{\bar u_b}\Big).$$
- The ratios $u_m/\bar u$ are computed in logs (LSE), as in §3, so nothing overflows.
- **Validity:** this is first order in $1/M$ and needs $\operatorname{Var}(u)<\infty$.
  - With $M=500$, D1 (`coverage_diagnosis.md`) found no finite-M bias at $M\ge100$, and the largest path's share of $\sum u$ stayed ≤ 17%.
  - With $M=20$ (P4) the approximation is rough. This is stated with the P4 result, and the P4 choice carries no confirmatory weight (D-008).
- **Consistency check (test):** when $b$ is a constant policy, the formula reduces to `ce_standard_error` of $a$.

**Selection rule** (§6, written as an algorithm):
1. $\hat c=\arg\max_c\widehat{CE}_c$.
2. Tie set: $\mathcal T=\{c:\widehat{CE}_{\hat c}-\widehat{CE}_c<2\,\widehat{\operatorname{se}}(\widehat{CE}_{\hat c}-\widehat{CE}_c)\}$. The tie set is defined relative to $\hat c$ only (no chaining), and $\hat c\in\mathcal T$.
3. From $\mathcal T$, choose the least-trading configuration:
   - P3: the largest δ.
   - P4: lexicographically the smallest $K$, then the largest $P_{\min}$, then no-rebuy on.

**Logging and order of operations** (all done by the script, before anything is printed):
- The script appends one `purpose = calibration` row per configuration to `experiments/log.csv`, with $\widehat{CE}$, its s.e. and $\widehat{CE}-\widehat{CE}_{\hat c}$ with its paired s.e. `n_configs_in_family` is 6 for P3 and 12 for P4.
- It then writes `experiments/phase6/calibration.yaml` with the per-configuration wealth summaries, and, for P4, the solve-quality reports of D-008: the share of time-limited solves, P2 fallbacks, and gaps.
- Only then is the output inspected.

**Freeze.**
- `config/experiments/phase6_selected.yaml` holds δ̂, the P4 configuration, the 𝒦 block length, the seed and the git hash.
- It is committed in its own batch before any run on $\mathcal E$.
- The frozen parameters apply to **every** Layer-C run, confirmatory and secondary, including the D-009 $H=24$ analysis. There is no per-scenario recalibration.

**Compute.**
- P3: 7 × 500 paths × about 1 s, serial per configuration, about 1 h CPU.
- P4: 12 configurations × 20 paths × 120 MIQP solves at a median of 10 s, about 80 CPU-h. One process per configuration gives about 7 h on 12 cores. This is within the 40-h D-008 projection, which covered evaluation as well.

**Batches.**
- (g1) Paired CE-difference s.e. and the selection rule, as pure functions with tests.
- (g2) The calibration script with a smoke run, then the run (P3 first, then P4).
- (g3) The freeze file.

### 6.2 Per-policy half-spread (addendum 2026-11-25, before any run on 𝓔; approved 2026-11-25)

**Problem.**
- Every spread scenario in `frictions.yaml` has two values: $s_{P0}$ for the S&P 500 ETF and $s_{IND}$ for the industry ETFs (`spreads.md`). For example, S1 has $s_{P0}=1.86$ bp and $s_{IND}=10.25$ bp.
- The simulator's `Costs.half_spread` is a single scalar, and the harness passes one `Costs` to every policy.
- Charging $s_{IND}$ to P0 would bias every H4 comparison toward the active policies, by roughly $\Delta s\approx 8.4$ bp on each euro P0 buys and sells.

**Proposition 3 (a per-policy scalar is exact here).** Assume:
- (A1) the engine charges the spread only on executed trades: a buy pays $P_i(1+s_i)$, a sell receives $P_i(1-s_i)$, and the same holds at terminal liquidation (`simulator.md`);
- (A2) P0 trades only `_MKT`, and P1–P4 trade only the 49 industry ETFs. This includes P4's P2 fallback (`policies.md` §0, §2);
- (A3) a policy's decision rule uses the spread only of the assets it trades (P1–P4 read `costs.half_spread`; P0 reads no costs).

Then, for every path, running policy $j$ with the scalar $s_{g(j)}$ of its asset group $g(j)\in\{P0, IND\}$ gives the same trades, taxes and $W_T$ as a per-asset vector $(s_i)$ with $s_{\_MKT}=s_{P0}$ and $s_i=s_{IND}$ for the industries.
- *Proof.* By (A2) and (A3), policy $j$'s orders and their prices involve only assets in $g(j)$. By (A1), $s_i$ enters the account only through orders in asset $i$. So the vector and the scalar $s_{g(j)}$ give the same execution prices on every order, the same lots and tax state (both computed from those prices), and the same $W_T$. The argument goes by induction over the event chronology. ∎
- **Scope.** This is exact only under (A2). A future policy that mixes the market ETF with industry ETFs would need the vector form. None is planned, and the implementation checks (A2) at run time (below).

**Implementation (routine, given the proposition).**
- `Setting` gains `p0_half_spread: float | None = None`.
- A helper `costs_for(name, st)` returns `st.costs` with `half_spread` replaced by `p0_half_spread` when `name == "P0"` and the field is set. Otherwise it returns `st.costs` unchanged.
- `harness.wealth` passes `costs_for(name, st)` to `run_path`. Nothing else changes: `make_policy` gives P1–P4 `st.costs`, which is the IND spread, and P0 takes no costs.
- `None` keeps all earlier behaviour bit for bit. The coverage studies used one synthetic $s=0.001$ for both P0 and P2, which is a property of their synthetic world and is not changed. The calibration on 𝒦 has no P0.
- `load.scenario_costs(name)` reads one scenario from `frictions.yaml` and returns the industry `Costs` (F, F_plan, $s_{IND}$) together with $s_{P0}$. `calibration_k.primary_costs` is left as committed, because its output is frozen.
- **(A2) check:** after each `run_path`, the harness asserts that the assets traded are a subset of the policy's group. This is one set comparison per path, against the trade record `run_path` already returns.

**Alternative not chosen:** a per-asset spread vector in the engine. It is more general but touches the engine, `rules.py` and `miqp.py`, along with all their tests. Under Proposition 3 it gives identical results.

**Tests.**
- With $s_{P0}=s_{IND}$, results are identical to the scalar path, and so are all committed reproduction tests.
- With $s_{P0}\ne s_{IND}$, P1–P3 wealth is unchanged, while P0 wealth equals a run with the scalar $s_{P0}$.
- P0's $W_T$ is non-increasing in $s_{P0}$ (a `hypothesis` property, on a short synthetic path).
- `scenario_costs("S1")` returns the values in `frictions.yaml`, and an unknown scenario raises.
- The (A2) check raises on a stub policy that buys `_MKT` and an industry ETF.

**Batches of 6(h).**
- (h1) Per-policy spread (this subsection), with tests.
- (h2) The confirmatory run script on 𝓔, with its own short spec addendum first:
  - P0–P3 on the 10-point $C_0$ grid, $B=500$, $M=200$, $M_0=2{,}000$, seed 20261120, parameters from `phase6_selected.yaml`, and sup-t bands at the §5 levels;
  - profiling for the §4 compute gate runs on 𝒦, and smoke runs use 𝒦 or the synthetic world with `--no-log`. Data from 𝓔 is used only by the logged run.
- (h3) Exploratory P4, and the secondary runs of §7.
- (h4) The results note.

### 6.3 The confirmatory run on 𝓔 made concrete (addendum 2026-11-25, before any run on 𝓔; approved 2026-11-25)

This section only makes §1, §4 and §5 concrete for H4 and H5 (D-008). It changes no estimand, level or budget.

**Setting.**
- The primary configuration (§1): γ = 5, a = €100, H = 120, plan day 2, tax on, M5, TERs from `ter_map`.
- **Costs:** S1 from `scenario_costs("S1")`. This gives F = €1, F_plan = €0 and $s_{IND}$, with $s_{P0}$ set through `Setting.p0_half_spread` (§6.2).
- **Frozen parameters:** P3 δ = 0.25 from `phase6_selected.yaml`. The script reads the file and refuses to run if its hash differs from the committed version.
- **Mean block length:** 2, the frozen 𝒦 value (§4: chosen on 𝒦, never on 𝓔).
- **Policies:** P0, P1, P2 and P3 together, on common paths (CRN). The single run gives all three confirmatory comparisons: P2 − P0 and P3 − P0 (H4) and P3 − P1 (H5).
- **Grid:** the 10 values of $C_0$ in §1.
- **Budget:** B = 500 and M = 200, with the point estimate on M₀ = 2,000 paths, root seed 20261120. The layout is `harness.run`'s: child 0 is the point estimate and child k + 1 is replicate k.

**Compute gate (§4 rule, applied before the run).**
- **Profiling:**
  - Data: 𝒦 only.
  - Workload: 12 jobs of 20 inner paths each, for P0–P3 × 10 $C_0$, on 12 workers.
  - Output: mean CPU seconds $\bar t$ per (path, $C_0$) for all four policies together.
  - Logged as `purpose = profiling`. No wealth is inspected.
- **Projection:**
  - Total: $\hat T=\max\{M_0\cdot10\,\bar t,\ (BM+M_0)\cdot10\,\bar t/12\}$. The first term is the point-estimate job, which runs on a single worker.
  - **Approximation:** this assumes 𝓔 paths cost the same as 𝒦 paths, with the same policies, horizon and $N$.
- **Rule:** if $\hat T>7$ days, B becomes 250, and this is recorded in `deviations.md` as the §4 automatic rule before the run starts. The earlier estimate from synthetic timings was about 2.6 days.

**Execution and resumption (routine).**
- The script reproduces `harness.run`'s seed layout and maps `_replicate` itself, one job per replicate.
- It writes each job's `wealth[policy, c0, path]` and violation counts to `data/interim/phase6/confirmatory/job_<k>.npz` as the job finishes, so an interrupted run resumes by skipping files that already exist.
- **This is not a re-run.** Every job depends only on its seed child, so a resumed run gives identical numbers.
- **Test:** at a tiny size on the synthetic store, the per-job files reassembled equal `harness.run` exactly, with 1 and with 2 workers.
- **What is kept where:**
  - The raw replicate wealth is about 32 MB. It is git-ignored but reproducible, and `confirmatory.yaml` records its SHA-256 manifest.
  - The committed outputs are `experiments/phase6/confirmatory.yaml` and a per-replicate CE table `confirmatory_ce.parquet` (replicate × policy × $C_0$, about 20k numbers). The table is enough to recompute every band.

**Estimates and bands (§5, using the existing functions).**
- **Point estimates:** $\widehat{CE}_j(C_0)$ on the M₀ paths; $\widehat\Delta$ for each comparison; the MC s.e. of each $\widehat{CE}$ (`ce_standard_error`); and the paired MC s.e. of each $\widehat\Delta$ (`ce_diff_standard_error`), reported against $\hat\sigma_j(C)$ as a check that M₀ is large enough.
- **Bootstrap:** $\widehat\Delta^{*b}$ per replicate, then `sup_t_band` at $\alpha=0.05/2$ for P2 − P0 and for P3 − P0 (H4), and at $\alpha=0.05$ for P3 − P1 (H5).
  - Grid points with $\hat\sigma=0$ are excluded and listed (§5, degenerate case).
  - Pointwise 95% bands (`pointwise_crit`) are reported alongside, labelled nominal.
- **Also reported:**
  - `breakeven_sets` and `crossing_shares` for each comparison;
  - $\widehat\Delta/C_0$ and $\widehat\Delta/(C_0+Ha)$;
  - CE for all four policies on the grid (prereg: "all policies at all grid points").
- **Zero wealth:** the number of paths with $W_T\le0$ per policy and $C_0$, in the point estimate and across replicates. CE follows Lemma 1, with no exclusions.

**Logging and order of operations.** After all jobs, and before anything is printed, the script does two things in this order:
1. **It appends rows to `experiments/log.csv`.**
   - Three `purpose = confirmatory` rows: hypothesis H4 for P2 − P0 and for P3 − P0, with `n_configs_in_family` = 2, and H5 for P3 − P1 with `n_configs_in_family` = 1. Each has `metric = Delta|lower|upper`, with values joined over the grid.
   - Four `purpose = reported` rows with the CE of each policy.
2. **It writes `confirmatory.yaml`.** Only then is the output inspected.

**Readings, fixed now.**
- At a grid point where a band lies entirely above (below) 0, that point is a simultaneous-level rejection of Δ = 0 in favour of Δ > 0 (Δ < 0).
- Where the band contains 0, the result is "not rejected", never "equal".
- The headline is the H4 table (prereg §6).

**Smoke runs.** They use `--block K`, or the synthetic world, with `--no-log` and a scratch output folder, and they check structure only. The logged run is the first and only run of this script on 𝓔.

**If a bug is found after the 𝓔 run.** The fix and the re-run are recorded as a deviation, and both results are reported.

**Not in h2** (they go in h3 or h4): the CRN variance-reduction diagnostic (§4), the H = 24 analysis (D-009), P4, the §7 secondaries, VOI, and the §8 diagnostics (TC, DSR, decomposition, realized path).

**Batches.**
- (h2a) The run script: setting, gate, jobs, resumption and summaries, with the reassembly test and a 𝒦 smoke run.
- (h2b) The profiling run and the gate decision, then the 𝓔 run.

## 7. Secondary and exploratory runs

All of these are reported with nominal (pointwise 95%) bands and no confirmatory claim. They use a reduced budget, $B=100$ and $M=100$, labelled as such:
- γ ∈ {2, 10}
- F_plan = €1 (D-001)
- plan day 16
- a ∈ {50, 250}
- horizon $H\in\{60, 240\}$
- spread S0, S2, S3
- tax off
- the two-month readings O1-b, O2-b, O3-b
- the regular fee F ∈ {0, 2}
- VOI with M0
- Kelly (γ = 1) as a labelled benchmark

**"Two-month rule off"** (prereg) needs a switch the tax engine doesn't have. **Proposal:** implement it as "no deferral", i.e. `replay` returns raw FIFO results. Its validation test: "off" equals the FIFO results.

## 8. Reporting and diagnostics (plan §9.2, §9.4)

**Performance and decomposition** (on the $M_0$ point-estimate paths, and on the single realized $\mathcal E$ path, the latter descriptive only):
- $W_T=C_0+Ha+$ net investment profit
- time-weighted and money-weighted returns, kept separate; contributions are never counted as profit
- Sharpe ratio and IR against P0
- maximum drawdown, turnover, fees, taxes, and deferred losses at T
- the 2020 and 2022 episodes inside $\mathcal E$; 2008 falls in $\mathcal K$ and is not evaluated

**P4 solve quality** (D-008): the share of time-limited solves, the P2 fallbacks, and the absolute and relative gaps, for each configuration and run.

**Overfitting diagnostics:** the probabilistic and deflated Sharpe ratios (Bailey & López de Prado 2014), with the number of trials $N$ taken from `experiments/log.csv` (distinct configurations). Applied to the monthly active return of each active policy against P0.

**Transfer coefficient** (plan §9.2). With forecast vector $\alpha$ and implemented active weights $\Delta w=w-w_{P0}$, define the **risk-adjusted TC**
$$TC=\frac{\Delta w^\top\alpha}{\|\hat\Sigma^{1/2}\Delta w\|_2\,\|\hat\Sigma^{-1/2}\alpha\|_2}=\operatorname{corr}_{\hat\Sigma}\big(\hat\Sigma^{1/2}\Delta w,\ \hat\Sigma^{-1/2}\alpha\big),$$
computed with Cholesky solves, never with an inverse.

**Lemma 2.** For $\hat\Sigma\succ0$: $|TC|\le1$, with $TC=1$ iff $\Delta w=c\,\hat\Sigma^{-1}\alpha$ for some $c>0$ (the unconstrained mean–variance active portfolio).
- *Proof.* $\Delta w^\top\alpha=(\hat\Sigma^{1/2}\Delta w)^\top(\hat\Sigma^{-1/2}\alpha)$; apply Cauchy–Schwarz, with equality iff the two vectors are positively proportional. ∎

**Example (plan §9.2): weight correlation is not exposure.** Take three assets, where assets 1 and 2 are highly correlated: $\hat\Sigma=\begin{psmallmatrix}1&0.9&0\\0.9&1&0\\0&0&1\end{psmallmatrix}$ and $\alpha=(1,0,0)$. Compare $\Delta w_A=(1,-1,0)$ with $\Delta w_B=(1,-0.6,-0.4)$.
- The Pearson correlation of the two weight vectors is **0.92**.
- Their TCs are **0.97** and **0.66**.
- Their active variances are $\Delta w^\top\hat\Sigma\Delta w=0.20$ and $0.44$.
- $A$ hedges asset 1 with its close substitute, asset 2. $B$ moves 40% of the hedge to the uncorrelated asset 3, which adds risk unrelated to $\alpha$.
- These values were computed numerically while drafting, and a test (§9.5) will recompute them.
- *Note:* with only two assets, the Pearson correlation of two weight vectors is always ±1, so a two-asset example cannot make this point.

**Reporting cadence:** TC per month, averaged per policy and $C_0$.

## 9. Validation on simulated data and unit tests

1. **CE:** closed form for log-normal $W$, with $CE=\exp(\mu+(1-\gamma)\sigma^2/2)$ for $\log W\sim N(\mu,\sigma^2)$; LSE stability at extreme values; Lemma 1.
2. **Sup-t:** with one grid point it equals the pointwise percentile-t band; it lies between the pointwise band and the Bonferroni band; and its coverage is correct in a Gaussian test with known correlation.
3. **Politis–White:** on simulated AR(1) series the selected block length grows with φ, and it matches published values for one known series, *to be identified when implemented*.
4. **Coverage study of the whole procedure** (the acceptance test of the estimator):
   - A synthetic world of i.i.d. monthly bundles from a fixed distribution (Gaussian industry returns with a known small cross-sectional predictability, using the same signal structure).
   - The cheap pair (P2 vs P0), 3 values of $C_0$, and F = €1.
   - The true Δ is computed by brute force with $10^5$ paths.
   - On 200 synthetic histories of length 141, run the two-level procedure at reduced budget ($B=100$, $M=100$) and record whether the sup-t band covers the true Δ at all 3 grid points.
   - **Acceptance:** empirical coverage ≥ 0.95 − 2·MC s.e. (≈ 0.92). The bands are designed to be conservative.
   - **Failure:** stop and report. No retuning toward coverage.
5. **TC:** Lemma 2 (bounds, equality case), and the §8 example values.
6. **Determinism:** the same seed gives identical $\widehat\Delta$, including under different numbers of worker processes.

## 10. Holdout (prereg §7, unchanged)

After everything above is frozen and committed:
- (i) Layer A on $\mathcal H$
- (ii) each policy on the **single realized 36-month path**, for every $C_0$, with realized after-tax wealth, fees and taxes. This part is **descriptive**: a 36-month path cannot estimate a 10-year CE.

## 11. Anti-leakage checklist applied here

- Bundles pair the forecast from origin $m-1$ with the returns of $m$. No realized future quantity enters a decision (the information-set tests already pass for P1–P4).
- Calibration uses $\mathcal K$ only. The selected parameters are committed before $\mathcal E$ is used.
- The block length is chosen on $\mathcal K$.
- The holdout is never read: all data access goes through `guard_daily` and `targets.parquet`, whose last origin is 2023-08.
- $\hat\Sigma$ uses data up to the origin only (D-007, `rolling_ledoit_wolf`).

## 12. Decisions requested

1. Blocks partitioned by bundle month: $\mathcal K$ = 143 months, $\mathcal E$ = 141 (§2).
2. The CE zero-wealth rule: a consequence of the utility, reported, not altered (§3, Lemma 1).
3. The block-length rule: the larger of the market and active-return Politis–White values on $\mathcal K$ (§4).
4. A point estimate with $M_0=2{,}000$; seeds; and the compute gate (reduce to $B=250$ if the projection exceeds 7 days) (§4).
5. Calibration: $M_{\mathcal K}=500$ for P3, the tie rule toward less trading, and logging before inspection (§6).
6. The secondary list and its reduced budget ($B=M=100$), and "two-month off" implemented as raw FIFO (§7).
7. The risk-adjusted TC definition (§8).
8. The coverage study as the estimator's acceptance test, with its threshold (§9.4).

## 13. Implementation batches (each ≤ ~150 lines, with tests)

- (a) CE with LSE, and Lemma 1
- (b) sup-t bands, break-even sets and crossing counts
- (c) the Politis–White block length (with the 2009 correction)
- (d) the bundle store (EUR daily returns, $w^*$, $\hat\Sigma$, $\hat\mu$ per month) and the path builder from index paths
- (e) the run harness (CRN across policies and $C_0$, seeds, multiprocessing, outputs), with the determinism test
- (f) the coverage study (a run, logged)
- (g) calibration on $\mathcal K$ (a run, logged), then freeze
- (h) the confirmatory and secondary runs on $\mathcal E$ (logged before inspection), and the results note
