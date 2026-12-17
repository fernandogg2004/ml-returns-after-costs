# Do ML return forecasts survive a small investor's costs and taxes?

**Fernando González González** · [Paper (PDF)](paper/main.pdf) · [Executive summary](docs/executive_summary.md)

A Spanish retail investor starts with €50 to €50,000, adds €100 a month, pays €1 per order on a European neobroker, and is taxed under IRPF (FIFO lots, the two-month rule, progressive rates). When, and by how much, does the predictive value of machine-learning return forecasts survive?

This is a pre-registered study on 49 US industry portfolios converted to EUR: a walk-forward forecasting pipeline, an event-driven simulator with exact Spanish tax lots, and simultaneous confidence bands over the starting capital.

![Difference in certainty equivalent, with simultaneous bands](paper/figures/delta_bands.png)

## Results

| Question | Answer |
|---|---|
| Do the forecasts predict returns? | Weakly: mean rank IC about 0.02. Nothing survives the multiple-testing correction, and LightGBM does not beat ridge. |
| Do ML policies differ from a passive ETF savings plan? | Not detectably, at any starting capital. Point estimates favour the passive plan, but the bands are 4–5 times wider than the estimates. |
| Does trading less beat monthly rebalancing? | **Yes, for every starting capital up to €10,000**, simultaneously at 95%. |
| Is the €1 fee the reason? | Only partly: about 20% of that gap at €1,000. Most of it comes from full exposure to a weak forecast. |
| Does the holdout agree? | It is consistent with the above: one 36-month path, run once, descriptive only. |

**What this does not show:** that ML signals have no value, or that the passive plan is better. A non-rejection is not evidence of equivalence. The results concern industry portfolios under one broker's fees and one country's tax rules.

## How it works

1. **Data:** Fama–French industries and ECB exchange rates, point in time, with the last 36 months locked as a holdout.
2. **Forecasts:** ridge, elastic net and LightGBM, refitted yearly with purging; neural networks as an exploratory extension.
3. **Policies:** P0 passive plan, P1 monthly rebalancing, P2 contributions only, P3 no-trade band, P4 mixed-integer optimiser (exploratory).
4. **Simulator:** fees, spreads, savings-plan dates, FIFO lots and the two-month rule.
5. **Evaluation:** difference in after-tax certainty equivalent, with a two-level stationary bootstrap and sup-t bands.

## Where to look

| Path | Contents |
|---|---|
| [`src/project/`](src/project/) | The library: data, models, risk, policies, simulator, evaluation |
| [`scripts/`](scripts/) | One script per logged run, plus the paper's figures and tables |
| [`docs/preregistration.md`](docs/preregistration.md), [`docs/deviations.md`](docs/deviations.md) | What was fixed in advance, and every later change |
| [`docs/math/`](docs/math/) | Mathematical specification of each component |
| [`docs/results/`](docs/results/) | Results notes, each with what it does and does not justify |
| [`config/frictions.yaml`](config/frictions.yaml) | Fees, spreads and tax rates, with sources and verification dates |
| [`experiments/`](experiments/) | Committed results and the log of every run |

## Run it

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```
uv sync --frozen
uv run streamlit run app/Home.py
uv run python scripts/reporting/figures.py
```

The second command opens a read-only dashboard of the results; the third rebuilds the paper's figures. Both use only the committed results.

Tests: `uv run pytest` on Linux. On Windows, PyTorch and the SCIP solver cannot share a process, so run the four deep-learning test files separately:

```
uv run pytest --ignore=tests/models/test_deep_nets.py --ignore=tests/models/test_deep_year.py --ignore=tests/risk/test_deep_models.py --ignore=tests/risk/test_deep_run.py
uv run pytest tests/models/test_deep_nets.py tests/models/test_deep_year.py tests/risk/test_deep_models.py tests/risk/test_deep_run.py
```

## Notes

- **Raw data are not included.** The full runs need them; sources are in [`config/data_sources.yaml`](config/data_sources.yaml). Tests that need raw data are skipped.
- **This is a clean snapshot.** Commit hashes in the notes and run records refer to the private development repository, as do a few intermediate outputs left out here. The daily paper-trading record is also kept there, so the dashboard's live page is empty in this copy.
- **Exploratory extensions** (deep volatility and return models, a CVaR target, a robust target, a one-step lookahead policy) are all inconclusive: see [`docs/results/`](docs/results/).
- This is research, not investment advice.
