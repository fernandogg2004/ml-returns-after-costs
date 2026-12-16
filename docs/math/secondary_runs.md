# Phase 6(h3): secondary and exploratory runs on 𝓔 — specification

> Status: **approved 2026-11-27**, including all six decisions in §9 (H = 240 under option (a)). Nothing in this document had been run when it was approved.
> It makes concrete `evaluation.md` §4 (CRN diagnostic) and §7 (secondaries), D-008 (P4 exploratory), D-009 ($H=24$) and `policies.md` §7 (VOI, Kelly). It changes no estimand, level or result of the confirmatory run (`8290c59`, note `fbfa659`).

**Order of writing (disclosed).** This document is written *after* the confirmatory results were seen. To keep the secondary set from being shaped by them:
- The list of runs is the pre-registered one (prereg §6 "everything else"; `evaluation.md` §7), taken over verbatim. Nothing is added or dropped, except where §9 asks you to decide (H = 240).
- Only budgets, seeds, implementation and reporting are fixed here, and every such choice is stated before any run.
- No secondary result can revise H4 or H5. If a secondary disagrees with the confirmatory result, both are reported and the confirmatory result stands.

## 1. Common rules (all h3 runs)

- **Data:** 𝓔 only (141 bundle months), through `load_store("E")` and `guard_daily`. The holdout is not read.
- **Frozen inputs** (from `phase6_selected.yaml`, hash-checked as in §6.3): block length 2, P3 δ = 0.25, P4 (K = 5, P_min = 0, no-rebuy on, 20 s).
  - **Modeling choice:** these are **not** recalibrated per scenario. The prereg (§7) selects policy parameters once, at the primary configuration on 𝒦. Recalibrating per scenario would add about 20 calibrations that were never registered, and would mix "the scenario changed" with "the policy changed".
- **Policies:** P0–P3 on common paths (CRN), except where a section says otherwise.
- **Comparisons reported per scenario:** P2 − P0, P3 − P0, P3 − P1, plus the CE of every policy on the grid, $\widehat\Delta/C_0$ and $\widehat\Delta/(C_0+Ha)$, zero-wealth counts and constraint violations.
- **Bands (secondary, `evaluation.md` §7):** pointwise 95% percentile-t (`pointwise_crit`), labelled **nominal**. No sup-t band and no rejection language, except for $H=24$ (§3).
- **Budget (§7):** $B=100$ outer replicates of $M=100$ inner paths.
  - *Concretization:* §7 does not fix the point-estimate size. **Proposal: $M_0=1{,}000$.** At $M_0=2{,}000$ the confirmatory MC s.e. was 3–9% of σ̂; halving $M_0$ multiplies it by about √2, to about 4–13%. That is small next to the reduced-budget σ̂, which is itself inflated by the larger inner noise at $M=100$.
- **Seeds:** one root `SeedSequence(20261127)` for every secondary scenario at $H\le141$, with the §6.3 layout (child 0 = point estimate, child k + 1 = replicate k).
  - **Lemma 3 (shared paths).** `index_paths` depends only on (seed, $T$, block length, $M$, $H$). So two scenarios that share these run on **identical month paths**, and for $H<H'\le T$ the $H$-paths are the first $H$ months of the $H'$-paths.
    - *Proof.* `index_paths` draws `stationary_indices(T, ·)` and keeps the first $H$ columns; nothing else consumes the generator. ∎
  - **Consequence:** between-scenario contrasts (VOI §4, Kelly §5) are CRN differences. Results of different scenarios are positively correlated, so **they are not independent replications** of each other, and agreement across scenarios is weaker evidence than it looks.
- **Logging, before anything is printed, per scenario:**
  - three `purpose = secondary` rows, one per comparison (`metric = Delta|lower|upper`, values joined over the grid);
  - four `purpose = reported` rows with the CE of each policy;
  - `hypothesis` = the scenario id; `n_configs_in_family` = the number of secondary scenarios (S, §2).
  - Every scenario counts as a distinct configuration in the deflated-Sharpe trial count (§8 of `evaluation.md`).
- **Multiplicity, stated now:** S ≈ 20 scenarios × 3 comparisons × 10 grid points gives about 600 nominal intervals. They are strongly dependent (Lemma 3, and neighbouring $C_0$). Under a global null, about 5% of them would exclude 0 at any one point. **No single secondary exclusion is read as a finding.** Secondaries are read only as patterns: the sign and size of $\widehat\Delta$ across scenarios and $C_0$.

## 2. The secondary scenarios at the reduced budget

Each scenario changes **one** thing from the primary configuration (γ = 5, a = €100, H = 120, F = €1, F_plan = €0, plan day 2, S1, tax on, O1-a/O2-a/O3-a, M5). Values come from `config/frictions.yaml` where they are facts.

| id | change | source of the value |
|---|---|---|
| `R0` | none: the primary configuration at the secondary budget | reference (see below) |
| `g2`, `g10` | γ = 2, 10: targets $w^*_\gamma$ for P1–P3, and CE at the same γ | prereg §5; `targets.parquet` has both |
| `fplan1` | F_plan = €1 | `fee_plan_execution.plan_fee_1` (D-001) |
| `day16` | plan day 16 | `plan_execution_day_of_month.day_16` |
| `a50`, `a250` | a = €50, €250 | prereg §5 |
| `h60` | H = 60 | prereg §5 ("5 years") |
| `h240` | H = 240 | prereg §5 ("20 years"); **decision §9.2** |
| `s0`, `s2`, `s3` | spread scenarios S0, S2, S3 (both $s_{IND}$ and $s_{P0}$) | `spread.scenarios` |
| `taxoff` | tax off | prereg §6 |
| `o1b`, `o2b`, `o3b` | one two-month reading flipped to b, the other two at a | `tax_scope.md` §3 |
| `tmoff` | two-month rule off: raw FIFO results (§7a) | `evaluation.md` §7 (decision 6, approved) |
| `f0`, `f2` | regular fee F = €0, €2 | `fee_regular_order_robustness_grid` |
| `voi` | model M0 ($\hat\mu\equiv0$) for P1–P3 | §4 |
| `kelly` | targets $w^*_{\gamma=1}$ for P1–P3, CE at γ = 5 | §5 |

**`R0` is not a second confirmatory run.** It differs from §6.3 in budget and seed, and it exists for two reasons: it is the M5 side of the VOI and Kelly contrasts (Lemma 3), and it gives every scenario a same-budget, same-path baseline. It carries no claim about H4 or H5. Its expected agreement with the confirmatory point estimates (within about 2 combined MC s.e.) is a check of the run, reported as such.

**Horizon scenarios.**
- `h60`: $H/T=0.43$. D4 (`coverage_diagnosis.md` §8) found bias ≈ 0.6 $s$ and over-dispersion $s^*/s\approx1.6$ in the synthetic world, and no coverage study was run at $H=60$. Its bands are labelled **not validated**.
- `h240`: $H/T=1.70$, beyond anything studied. It also needs a code change, because `index_paths` cannot draw paths longer than $T$ (§7b). See §9.2.

**Compute** (*approximation*: the confirmatory run cost about 13 core-seconds per 120-month path for P0–P3 × 10 $C_0$, and cost scales with $H$):
- one $H=120$ scenario: $(BM+M_0)\times13\text{ s}=11{,}000\times13\text{ s}\approx40$ core-hours, about 3.3 hours on 12 cores;
- 19 scenarios at $H=120$, plus `h60` (×0.5) and `h240` (×2): about **72 hours**;
- **gate:** profile on 𝒦 as in §6.3. If the projection exceeds 7 days, stop and report before running; there is no automatic reduction.

## 3. The $H=24$ secondary (D-009)

- **Licensed by** the $H=24$ coverage study (`coverage_diagnosis.md` §10, run `94f6cfd`: coverage 1.00, threshold 0.919; bias/$s$ ≈ 0.15–0.3).
- **Budget = the validated procedure:** $B=100$, $M=100$, $M_0=500$. Primary configuration otherwise, root seed 20261127. By Lemma 3, its replicate paths are the first 24 months of `R0`'s (same $M=100$). Its point-estimate paths are not, because $M_0$ differs (500 vs 1,000).
- **Bands:** sup-t at the confirmatory levels (P2 − P0 and P3 − P0 at $1-0.05/2$, P3 − P1 at 0.95), plus the pointwise band. Labelled **secondary and conservative**. The §6.3 reading rules apply to describe them ("band above 0", "contains 0"), but no confirmatory claim is made.
- **Assumption (transport, unverified):** the coverage study validated P2 vs P0 at 3 grid points in a synthetic world. Using it for 10 grid points, for the P3 comparisons and for 𝓔 is an extrapolation, and the note will say so.
- Cost: about 0.6 hours.

## 4. Value of information (VOI; `policies.md` §7, Proposition 3)

- **Estimand (secondary):** $\Delta^{ML}_j(C_0)=CE(P_j,\text{M5})-CE(P_j,\text{M0})$ for $j\in\{1,2,3\}$, at the primary configuration.
- **Estimator:** scenario `voi` against `R0`, on identical paths (Lemma 3). For each replicate $b$: $\widehat\Delta^{ML,*b}_j=\widehat{CE}^{*b}(P_j;\texttt{R0})-\widehat{CE}^{*b}(P_j;\texttt{voi})$, and pointwise nominal bands from these.
- **Reading:** Proposition 3 does not apply to fixed rules, so $\widehat\Delta^{ML}_j<0$ is a possible finding, not a contradiction.
- **What it isolates:** with $\hat\Sigma$, the long-only constraint and the industry universe unchanged, $\Delta^{ML}_j$ is the contribution of the M5 forecasts *within* policy $j$. It separates the ML signal from the risk-based tilt that $\Delta_j$ vs P0 mixes in.

## 5. Kelly benchmark (prereg §4; `policies.md` §7)

- P1–P3 driven by $w^*_{\gamma=1}$ (second-order Kelly, relative-tilt version), evaluated at the investor's γ = 5.
- Reported: CE on the grid, the difference with P0, and the difference with the same policy under `R0` (CRN by Lemma 3). Nominal bands.
- **Label:** a benchmark, not a candidate policy. With demeaned forecasts it is not growth-optimal Kelly (`policies.md` §7).

## 6. P4, exploratory (D-008)

- **Setting:** the primary configuration; $C_0\in\{1{,}000,\ 10{,}000,\ 50{,}000\}$; $B=M=20$ (D-008); frozen (5, 0, on); 20-s limit, gap $10^{-4}$.
- **Policies on common paths:** P0, P1, P2, P4. P2 is included because it is P4's fallback, and P1 because P4 − P1 was in the original H5.
- **Concretization:** D-008 does not fix $M_0$. **Proposal: $M_0=100$.** At $M_0=20$ the point estimate's MC s.e. would be comparable to σ̂ (it scales as $1/\sqrt{M_0}$ from about 90 at 2,000 paths, which gives about 900 at 20 paths, against σ̂ ≈ 2,300 at $C_0=1{,}000$).
- **Bands:** with $B=20$ a bootstrap quantile at 0.975 is just the largest replicate, so the pointwise percentile-t is not usable. **Proposal:** $\widehat\Delta\pm1.96\,\hat\sigma$, labelled *nominal, normal approximation, B = 20*.
- **Reported:** P4 − P0, P4 − P1 and P4 − P2, with CEs; the D-008 solve quality for every run (time-limited share, P2 fallbacks, absolute and relative gap quantiles), as in `calibration_k.py`.
- **Root seed:** 20261128 (a different budget, so no path sharing is possible anyway).
- **Compute gate (D-008 rule, with $M_0$ added):** profile on 𝒦. If evaluation projects to more than 72 hours on 12 cores, halve $B$, $M$ and $M_0$ (to 10, 10, 50), and report which branch applied. *Rough expectation:* about 1,500 path–$C_0$ pairs at 600–1,200 s each, so 20–40 hours.
- **Reproducibility caveat:** a solve that hits the 20-s limit returns the incumbent found by then, which depends on CPU speed and load. P4 results are therefore reproducible only up to that. The run records hardware, worker count and the time-limited share. The other policies remain bit-reproducible.

## 7. Code changes needed (the only changes to committed code)

**(a) Tax switches in the harness.**
- `Setting` gains `readings: tuple[str, str, str] = ("a", "a", "a")` and `two_month: bool = True`. `harness.wealth` passes both to `run_path`, which already takes `readings`.
- `run_path` gains `two_month: bool = True`. When it is off, `_year_results` uses a new `fifo_results(trades)`: each sale's net FIFO result (the sum of its slice results), recognized in the sale's year, with nothing deferred.
- **Defaults reproduce today's behaviour exactly**, so the committed runs are unaffected.
- **Tests:**
  - `fifo_results` equals the sum of `LotLedger.sell` slice results per year;
  - on a trade log with no loss sale, "off" equals "a" (the two-month rule only acts on losses);
  - on the hand-computed two-month case of `tax_scope.md`, "off" recognizes the full loss in the sale year;
  - the harness passes the switches through: on a small synthetic run, the defaults reproduce the current wealth exactly.

**(b) Paths longer than the history** (only if `h240` is approved).
- `stationary_indices` gains `length: int | None = None` (default $T$): indices are still drawn modulo $T$, but the path has `length` steps. `index_paths` passes `length = max(T, H)`.
- **For $H\le T$ the call, and so the generator's consumption, are unchanged**, so every committed run is reproduced bit for bit. A test checks this against stored indices, and that a long path has valid indices with geometric runs.

**(c) Run scripts**, reusing `confirmatory_e.py`'s functions by import, without editing that committed script:
- `scripts/phase6/secondary_e.py`: the scenario table from a new `config/experiments/phase6_secondary.yaml`, per-scenario job folders with resumption, logging, and summaries;
- `scripts/phase6/p4_e.py`: P4 with its audit trail;
- `scripts/phase6/crn_diagnostic.py` (§8).

## 8. CRN variance-reduction diagnostic (`evaluation.md` §4; plan §9.3)

**Estimand.** For a comparison A − P at $C_0$, on $M$ paths: the MC variance of $\widehat\Delta$ with common paths, $v_{CRN}$, against that with independent path sets of the same size, $v_{ind}$. The ratio $\rho=v_{ind}/v_{CRN}$ is the variance reduction.

**Proposition 4.** If A and P are evaluated on independent path sets, $\operatorname{Var}(\widehat{CE}_A-\widehat{CE}_P)=\operatorname{Var}\widehat{CE}_A+\operatorname{Var}\widehat{CE}_P$.
- *Proof.* Independence makes the covariance zero. ∎
- So $v_{ind}$ needs no new simulation: the marginal variances of each CE, estimated from common paths, are the same as under independent sets.

**Estimators, on existing outputs only (no new simulation):**
1. **Delta method:** $v_{CRN}=$ `ce_diff_standard_error`², $v_{ind}=$ `ce_standard_error`(A)² + `ce_standard_error`(P)². Computed on the point-estimate job (𝓔, $M_0=2{,}000$) and on each of the 500 confirmatory replicates ($M=200$); reported as median and IQR over replicates.
2. **Empirical check:** split the 2,000 point-estimate paths into 20 disjoint sets of 100. $\hat v_{CRN}$ is the variance over sets of $\widehat\Delta_r$, and $\hat v_{ind}=\operatorname{Var}_r\widehat{CE}_{A,r}+\operatorname{Var}_r\widehat{CE}_{P,r}$ (Proposition 4). The interval for the ratio comes from resampling the 20 sets.

**Effect on the band (*approximation*).** By the law of total variance, $\operatorname{Var}\widehat\Delta^{*}=\operatorname{Var}_h\mathbb E[\widehat\Delta^{*}\mid h]+\mathbb E_h\operatorname{Var}[\widehat\Delta^{*}\mid h]$, and only the second term depends on CRN. So without CRN, $\hat\sigma_{ind}^2\approx\hat\sigma^2+\overline{(v_{ind,b}-v_{CRN,b})}$, and $\hat\sigma_{ind}/\hat\sigma$ is the factor by which the confirmatory bands would have widened. It is an approximation because the inner variances come from the delta method at $M=200$, which can be poor for a heavy left tail at γ = 5; the empirical check (2) is there to catch that.

**Deviation from the letter of §4 (decision §9.4).** §4 asked for "20 outer replicates with independent path sets". Disjoint subsets of the existing paths measure the same MC variance, on the actual 𝓔, at no compute cost. One `diagnostic` row per comparison is logged before the output is read.

## 9. Decisions requested

1. **The common rules of §1:** frozen δ and P4 configuration (no per-scenario recalibration); $M_0=1{,}000$; one shared root seed (Lemma 3); nominal pointwise bands; logging and the multiplicity statement.
2. **H = 240** ($H/T=1.70$, needs §7b). Options:
   - (a) run it as pre-registered, report point estimates and bands with the label "estimator not validated at $H>T$; bias expected to be large (D4 trend)", and draw no conclusion from its bands; or
   - (b) drop it, logged as a deviation, with this reason.

   **Recommendation: (a).** It is pre-registered, and the reason to doubt it can be stated in the note. Dropping a registered analysis after seeing the confirmatory result is the worse precedent.
3. **H = 24** at the validated budget, with sup-t bands labelled secondary and conservative (§3).
4. **The CRN diagnostic** on existing outputs instead of new replicates (§8).
5. **P4:** $M_0=100$; normal-approximation bands at $B=20$; P1 and P2 included; the gate rule with $M_0$ (§6).
6. **The compute gate** for the secondaries: stop and ask if the projection exceeds 7 days (§2).

## 10. Batches (each ≤ ~150 lines, with tests)

- **(h3a)** Tax switches (§7a), with tests.
- **(h3b)** Long paths (§7b), only if `h240` is approved.
- **(h3c)** `phase6_secondary.yaml` and `secondary_e.py`, with a smoke run on 𝒦 (`--no-log`, scratch folder) and the profile.
- **(h3d)** The CRN diagnostic (§8): script, logged run, short note.
- **(h3e)** The secondary runs on 𝓔 (logged before inspection), then $H=24$.
- **(h3f)** `p4_e.py`: profile, gate, logged run.
- **(h3g)** Results note for h3, with its "does / does not justify" section. The §8 diagnostics of `evaluation.md` (TC, DSR, decomposition, realized path) stay in h4.
