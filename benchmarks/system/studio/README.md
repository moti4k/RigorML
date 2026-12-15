# What changed when we gave the search more information?

[Studio](../../../STUDIO.md) · [Prediction protocol](PROTOCOL.md) · [Verify the counts](review.py)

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
python -m benchmarks.system.studio.transfer fetch .rigorml-runs/flow
python -m benchmarks.system.studio.transfer freeze .rigorml-runs/flow
python -m benchmarks.system.studio.transfer grade .rigorml-runs/flow --expect YOUR_PRINTED_DIGEST
```

`rounds` can also use prepositioned, hash-matched files in the run's `raw` directory with `--download` omitted. Timings are part of Arena receipts. A new execution creates new receipts. To run the optional browser checks on a **disposable** demo queue, install Playwright separately and run `python -m benchmarks.system.studio.ui_test` with a completed demo in a `serve --work` process. The test pauses and resumes that queue.
