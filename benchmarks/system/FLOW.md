# How much of a trading pattern persists?

[Study files](flow_replay.py) · [Conditional replay](flow-c113.json) · [November audit](flow-november.json) · [Earlier quote study](MICROSTUDY.md)

**A history of recorded trades supports a forecast of another recorded action.** It does not expose a trader's rejected orders, information set, inventory elsewhere or private objective. Many policies can produce the same fills. The observable target here is the buy indicator for a token. Buying the opposite outcome can express the opposite economic view.

## Data and scope

We use 21 daily partitions from [Polymarket Users](https://huggingface.co/datasets/vgregoire/polymarket-users/tree/91ddb961b090de18fd79e79edd8fa15f36ca11b9), prepared by Pat Akey, Vincent Grégoire, Nicolas Harvie and Charles Martineau, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [associated study](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6443103) and [trade-direction measurement research](https://arxiv.org/abs/2610.06412) motivate treating inferred actions cautiously. The data are historical. The live leaderboard API returned HTTP 403. The experiment selects active accounts using past observations. It makes no claim about leaderboard membership.

Only block timestamp, anonymous taker grouping key and `taker_bought` are loaded. Multiple matches at a single account and timestamp become one observation. We discard mixed-side timestamps. No terminal PnL, winner, resolution data or present-time execution price enters a feature. Neither the account keys nor the raw feed are included here.

## January and June 2025

Select the 100 most active accounts on the first three UTC days. Train a common logistic model with equal total weight per account. Keep the next hour as a gap. Test on the rest of the week. Of 100 accounts each, 97 returned in January and 96 in June. The populations may overlap across weeks. Prior observations can update a feature after the specified delay. This retrospective replay does not measure live feed latency.

The rolling control uses smoothed lifetime buy log odds. The challenger adds the last one, four and sixteen observed actions. Lower log loss is better. Each active follow-up account has equal weight.

| Week beginning | Available history ends | Rolling | Recent history | Accounts improved |
| --- | ---: | ---: | ---: | ---: |
| 6 January | 1 s earlier | 0.58126 | 0.56276 | 63 / 97 |
| 6 January | 60 s earlier | 0.58197 | 0.57605 | 56 / 97 |
| 6 January | 1 h earlier | 0.58435 | 0.58434 | 45 / 97 |
| 2 June | 1 s earlier | 0.54214 | 0.51943 | 72 / 96 |
| 2 June | 60 s earlier | 0.54301 | 0.53270 | 68 / 96 |
| 2 June | 1 h earlier | 0.54597 | 0.54499 | 58 / 96 |

The two weeks contain 2,823,924 raw rows and 41,274 plus 69,104 held observations. At 60 seconds, coefficients frozen in January scored **0.53555** in June. At one hour those coefficients scored **0.54778**, worse than June's rolling control. The account-level interval in the results file is descriptive. Accounts can respond to correlated events. The rolling control and common gap were added after a simpler exploratory comparison.

## November 2025 with a fixed decision clock

A more demanding question asks for the first unambiguous taker side in the next 15 minutes, conditional on one occurring. Choose the top 30 accounts by past activity from 3–5 November. Evaluate scheduled instants over 6–9 November. Of 5,961,058 raw rows that week we retain **9,482 eligible account windows at 384 instants**. Information stops 60 seconds before each decision. Labels expire at the end of the future window. RigorML splits chronologically, includes a gap, and purges late labels. The same accounts can recur. This population differs from the event study above.

| Development comparison | Pooled log loss on 3,883 predictions |
| --- | ---: |
| [Control using event history](flow_control.py) | 0.336860 |
| [A with fixed gain](flow_analogy.py) | 0.337534 |
| A with adaptive gain | 0.337393 |
| [B with bounded interactions](flow_research.py) | 0.335529 |

Two isolated Codex author sessions used the same development summary. A adapted [divisive normalization](https://doi.org/10.1038/nrn3136) to short and long histories. Dispersion on one clock attenuates contrast on the other. The gain switch helps by only 0.000141 against its own fixed version. It hurts on two of three development folds and the full proposal trails the basic model. The extra three fits for the disabled switch are a development diagnostic outside the 16-fit search budget.

B reviewed 485 eligible cards and a prior cross-task study containing ungraded hypotheses. Its estimator allows stale and concentrated activity to change how much the previous side matters. The coordinator also tested trees and selected the equal probability average of **control and B**. On confirmation, the gain interval over 11 time blocks was [0.00013, 0.00416]. On 2,446 final rows log loss moved from **0.325341 to 0.324158**, with a 14-block paired gain interval of **[−0.00076, 0.00280]**. The final comparison is inconclusive. The retained forecast does not isolate a causal benefit of the catalogue or an analogy.

A trading study would also need a no-action population, executable prices at arrival, fees, fills, inventory and risk. This experiment measured none of those outcomes. No orders were placed.

## Reproduce

Activate the project environment. Use a fresh local directory. Only the download commands need network access for the data. The optional author experiment sends development descriptions and selected research context to Codex. Review all new drafts before execution.

```bash
python -m benchmarks.system.flow_download /tmp/public-flow
python -m benchmarks.system.flow_replay /tmp/public-flow /tmp/replay.json
python -m benchmarks.system.flow_download /tmp/public-flow --november
python -m benchmarks.system.flow_grid /tmp/public-flow /tmp/grid
python -m benchmarks.system.flow_fixed /tmp/grid /tmp/fixed-replay.json
```

The [source manifest](flow-november-sources.json) pins seven additional files. [The fixed replay](flow_fixed.py) refits the archived estimators without a hosted model. The replay matched the logged confirmation and final log losses. The full hosted session used `lab run` with `--engine author --analogy --read-all`, a reviewed local study, seed 113 and a 16-fit budget at revision `eccb6a7`. Agent proposals can vary across sessions. Final labels must stay outside the proposal process.
