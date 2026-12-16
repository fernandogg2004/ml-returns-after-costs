# Bias and data-quality report (Phase 1, design R3)

**Numbers from:** `python scripts/reports/phase1_data_report.py`, which reads only holdout-guarded data (snapshot 2026-11-19).
**Sample for estimation:** feature months 1970-01 → 2023-08 (644 months, 31,551 industry-months). The holdout (label months 2023-10 → 2026-09) is excluded.

## 1. Survivorship and delisting

- **Asset level: free of survivorship bias by construction.** French builds the industry portfolios from CRSP, including firms that later delisted and their delisting returns (data audit §1, #5). The free-data failure that motivated R3 (missing delisted single stocks, `docs/data_audit.md` §2–3) does not arise here.
- **Industry composition is point-in-time.** French assigns firms to industries at the end of June of year $t$ using the SIC code at that time (Compustat FY $t-1$, else CRSP), per French's detail page, verified 2026-11-19.
- **The plan's survivorship quantification against a current-constituents universe** (plan §3) applies to single stocks. It is deferred to the exploratory R1 panel.

## 2. Cross-section size

- $N_t$ = 49 in every month except 1970-01 → 1970-05, where it is **48**: Healthcare (`Hlth`) has returns only from 1969-07, so its 11-month momentum first exists in 1970-06.
- No industry leaves the universe after that.

## 3. Missing data (inside $\mathcal U_t$, before imputation)

| Feature | Missing % | p1 | Median | p99 |
|---|---:|---:|---:|---:|
| mom | 0.00 | −0.478 | 0.107 | 0.859 |
| rev | 0.00 | −0.178 | 0.011 | 0.187 |
| vol1 | 0.00 | 0.019 | 0.048 | 0.202 |
| vol12 | 0.00 | 0.025 | 0.053 | 0.175 |
| beta | 0.08 | 0.160 | 1.065 | 1.943 |
| bm | 0.02 | 0.070 | 0.450 | 1.780 |
| size (log $M) | 0.00 | 3.22 | 6.81 | 10.28 |
| nfirms (log) | 0.00 | 1.39 | 4.09 | 6.29 |

- Imputation (missing → median rank, plus an indicator) therefore affects **under 0.1%** of cells. The assumption that it is uninformative about labels (spec §5) has negligible scope.
- Labels: **0 missing** in the estimation sample.
  - The one missing label in the full file is Rubber, July 1943, outside the sample. The row stays in that month's ranking and is excluded from estimation, per the amended $\mathcal U_t$.
- Negative aggregate book equity (Smoke, ≈ 2015 onwards) is **kept** and ranks lowest (spec amendment §5). It is not counted as missing.

## 4. Currency conversion

- EUR labels start with feature month **1999-01** (label month 1999-02). Earlier labels are USD. The pre-registration lemma (§1.2) shows the demeaned target is a positive multiple of the USD one, so ranks coincide.
- **Diagnostic, guarded months 1999-03 → 2023-09.** The monthly EUR label vs. compounded daily EUR returns differs by a median of **1.03 bp** and a 99th percentile of **16.02 bp**. For the same months in USD (French's monthly file vs. its own daily file), the figures are 1.03 bp and 15.95 bp. So the discrepancy is essentially **French's monthly/daily construction difference**, and our FX handling adds about 0.07 bp at the 99th percentile.
- The same-day ECB-fix vs. US-close timing mismatch (spec §3) is an *approximation* that stays in the daily EUR returns. It has no material effect on monthly returns, given the above.

## 5. Point-in-time verification

- `tests/data/test_pit.py` rebuilds the entire panel from inputs truncated at the end of month $t$. It asserts equality of every feature in row $t$, on synthetic data and on 7 real months (1970-06 → 2023-08).
- A mutation check confirmed the test detects injected leaks: momentum using $t+1$, and BE/ME used from January instead of July.

## 6. Known limitations (not detectable by our tests)

1. **Source revisions.** French's files are rebuilt from each CRSP release. Past values can be revised, and the snapshot freezes one vintage (CRSP 202609). Features at historical $t$ use today's vintage of past data, not the vintage available at $t$. *Modeling assumption*: revisions to value-weighted industry returns are negligible for our purposes. They cannot be quantified without archived vintages.
2. **BE/ME availability** relies on the Fama–French convention (fiscal-year $t-1$ book equity known by June $t$). This is a pre-registered *assumption*, not verified against filing dates at the industry level.
3. **Tradability.** The 49 industries are traded through **hypothetical** UCITS ETFs (TER drag only, no tracking error; pre-registration §1.1). Real sector ETFs exist mostly since 2015 and only for about 11 sectors.
4. **Macro series: checked against ALFRED on 2026-11-19.** Each series as published on 2005-01-03 and 2015-01-02 (ALFRED vintages, downloaded with permission to the scratchpad) was compared value by value with the snapshot.
   - **GS10, BAA, AAA:** no revisions (621–1,151 overlapping months).
   - **TB3MS:** 2 months revised by 0.01 percentage point (2002-02: 1.73 → 1.72; 2002-04: 1.72 → 1.71).
   - **Conclusion:** the claim of no material revision holds. `term` and `def` are used from the current snapshot without vintages, and the 0.01 pp TB3MS revisions are negligible relative to monthly variation in the spread.
5. **Holdout-touch disclosure.** During batches (c)–(e), before the holdout lock existed, data-quality diagnostics read raw files through 2026-09:
   - file structure
   - monthly vs. daily FX consistency
   - feature coverage and range summaries

   No model, signal, IC, label-based or portfolio quantity was computed on holdout months. All Phase 1 results above use guarded data only.
