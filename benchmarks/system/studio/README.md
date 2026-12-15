# What changed when we gave the search more information?

[Studio](../../../STUDIO.md) · [Prediction protocol](PROTOCOL.md) · [Verify the counts](review.py)

## How much search did these tasks need?

We ran **96 new searches** on 18 familiar public tasks, changing only the maximum number of adaptive trials within each layout. Each arm started from the same model menu with 180 seconds available. The [runner](budget.py) sealed all choices before evaluating any of them. The 14 tabular tasks had two seeds (181 and 1181). Each time series had one chronological layout. The [full table](budget.json) includes actual trials, elapsed time, development loss and held loss for all 32 layouts.

| Trial cap | Candidates tested | Median seconds to decision | Wins vs one trial | Ties | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 0.247 | reference | | |
| 4 | 128 | 0.343 | 1 | 17 | 0 |
| 8 | 226 | 0.411 | 1 | 17 | 0 |

Trials count attempts after the starters. Some menus ran out before eight. Time measures the Arena search through refit and prediction checks on this CPU. It excludes process startup and subsequent audit. For a layout the improvement in points is `200 × (reference loss − candidate loss) / (reference loss + candidate loss)`, zero if both losses are zero. Average within each task first. Values within ±0.5 points count as ties.

Only `calendarDOW` crossed the threshold, gaining 19.56 points in development and 14.06 in the audit with either larger cap. Increasing the cap from four to eight spent another 98 attempts. **These results support checking the return on search before adding runs.** They do not measure unrestricted invention or performance against another agent. The previous panel below uses different seeds and treatments.

## What happens if we forecast every interval?

The [earlier direction study](#a-later-week-of-prediction-market-events) conditioned on knowing that a trade took place. We repeated the exercise on the same public weeks with a three-class target. Of 11,520 scheduled later windows, 3,151 contained no unambiguous event, 7,509 first showed a sell and 860 first showed a buy. We select on November 9 and refit through that day. Both weeks were familiar before this new question was asked. [Protocol](PROTOCOL.md) · [Code](participation.py) · [Decision and scores](participation.json)

| Forecaster | Nov 9 log loss | Nov 13–16 log loss | Nov 13–16 activity log loss |
| --- | ---: | ---: | ---: |
| Class frequencies | 0.71952 | 0.85592 | 0.61521 |
| Three-feature logistic | 0.42326 | **0.37871** | **0.14956** |
| Full logistic | 0.41314 | 0.38066 | 0.15256 |
| Locked histogram boosting | **0.40623** | 0.38639 | 0.15368 |

Lower is better. Activity combines the two event classes. The simple logistic model used event age, last side and buy frequency. It beat the preselected tree on all four later days. The tree remains the original selection. Treat that reversal as a reason to compare simpler models prospectively. The earlier conditional loss uses a different outcome space and population. No test of trading returns was performed.

## More trials and a growing history

We repeated 18 public tasks from the [Arena panel](../arena16/sources.json). These are familiar datasets with new split seeds. Four forecasting tasks used one chronological layout each. Fourteen tabular tasks used two seeds each. The 32 layouts each received three searches, giving 96 runs.

| Selected model compared with | Wins | Ties | Losses | Mean change in points |
| --- | ---: | ---: | ---: | ---: |
| Four adaptive trials vs strongest starter | 2 | 15 | 1 | +1.836 |
| Four adaptive trials vs one trial | 1 | 16 | 1 | +0.039 |
| Four adaptive trials with history vs four without | 0 | 18 | 0 | 0.000 |

The same starting models were available on every arm. One trial means one change after those fits. We used the contest decision rule, capped each search at 180 seconds and measured loss on the same held units. For each layout compute 200 × (reference loss − selected loss) / (reference loss + selected loss), then average within task. Changes within ±0.5 points count as ties. The result on `calendarDOW` rose 4.19 points with more attempts, while `prnn_synth` lost 3.49.

A growing history received one split's paired development comparisons per completed family. We locked every arm and seed of a task before adding its feedback. None of the audit scores were used for that update. All 96 choices were saved before grading. The ledger accumulated **68 comparisons**. Transfer changed the order of tested methods on **9 of 32 layouts**. The resulting losses were identical. The initial task had no prior entries. We keep transfer opt-in.

This test measures the effect of reordering an existing menu, with a fixed task order. It does not evaluate arbitrary new programs, demonstrate improvement at unlimited budgets or compare an assistant against a standalone agent. Seed, fitted software, available time and hardware can change the results. [Runner](rounds.py) · [All decisions and scores](rounds.json)

## A later week of prediction-market events

The [protocol](PROTOCOL.md) uses [public Polymarket activity compiled by Vincent Grégoire](https://huggingface.co/datasets/vgregoire/polymarket-users), CC BY 4.0. Two weeks contained 11,970,280 input records. We aggregated simultaneous fills, selected a cohort from the first three days of each week and required a trade in the following 15 minutes. A scheduled forecast used history ending at least one minute earlier. Only **9,482** examples in the first week and **8,369** in the later week qualified. The estimand is the side of the next unambiguous taker event **conditional on participation**.

| Method | Nov 9 log loss | Nov 13–16 log loss | Nov 13–16 Brier |
| --- | ---: | ---: | ---: |
| Running buy frequency | 0.33253 | 0.31823 | 0.08965 |
| **Locked logistic model** | **0.32543** | **0.31343** | **0.08898** |
| Histogram boosting | 0.33333 | 0.31484 | 0.08957 |
| Boosting plus clock contrasts | 0.33573 | 0.31456 | 0.08939 |

Lower is better. The logistic model uses smoothed historical log odds, the last side and the share of buys among the last 4 and 16 events. It beat running frequency on all four later days. The experimental contrasts compare fixed event counts to fixed time windows, downweighting thin activity. They helped the tree on two of four days and hurt on the other two. They did not overtake the logistic model.

The observation unit is a conditional event. There are no simulated entries, exits, transaction costs or verified returns. A forecast cannot be acted on with advance knowledge of participation. The four daily blocks are dependent and may share accounts with earlier periods. [Results and forecast hashes](results.json) · [Implementation](transfer.py)

## Reproduce

From the checkout with core and Studio dependencies installed, run `python -m benchmarks.system.studio.review` to check selection receipts and recompute the comparisons offline. The digests check consistency with stored records. They cannot establish an external timestamp or guarantee that scores were honest.

To refit, use fresh directories. The two download commands below retrieve public provider data. Review each dataset's conditions first. Keep raw records and working files private.

```bash
python -m benchmarks.system.studio.rounds .rigorml-runs/rounds --download > rounds-local.json
python -m benchmarks.system.studio.budget .rigorml-runs/budgets --download > budgets-local.json
python -m benchmarks.system.studio.transfer fetch .rigorml-runs/flow
python -m benchmarks.system.studio.transfer freeze .rigorml-runs/flow
python -m benchmarks.system.studio.transfer grade .rigorml-runs/flow --expect YOUR_PRINTED_DIGEST
python -m benchmarks.system.studio.participation .rigorml-runs/flow
python -m benchmarks.system.studio.participation .rigorml-runs/flow --expect NEW_PARTICIPATION_DIGEST
```

`rounds` can also use prepositioned, hash-matched files in the run's `raw` directory with `--download` omitted. Timings are part of Arena receipts. A new execution creates new receipts. Use a separate digest for each market study. The participation command verifies the saved decision and reproduces development predictions before scoring the later week.

## Inspect the interface

`python -m unittest benchmarks.system.tests.test_studio18` checks the new receipts, boundary conditions, matching, dispatch and preview. Generate an offline copy and exercise its controls using a separate Playwright installation with Chromium available.

```bash
python -m benchmarks.system.studio.preview /tmp/RigorML-Studio.html --index
python -m benchmarks.system.studio.ui_test --file /tmp/RigorML-Studio.html
```

`session.json` records a Linux test queue with public and synthetic jobs. It excludes live process lists and management tokens. The 64 points per curve come from staged predictions of the development tree after fitting. Time between these points does not measure training speed. The queue timeline is a snapshot. To exercise live actions, use `--port` instead of `--file` **only on a disposable `serve --work` queue**. The browser test can pause, resume, release, prioritize and hold jobs.
