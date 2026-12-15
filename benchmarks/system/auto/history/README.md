# Can past experiments choose the second model?

[Design](PROTOCOL.md) · [Data sources and hashes](data.json) · [Scores and fit costs](report.json) · [Use your own models](../../../../RESEARCH.md#test-a-new-order-of-experiments)

**Keep the independent order.** On 13 of the 14 transfer tasks the five nearest prior tasks proposed the same second model as the independent solver. On the remaining task the direction of the effect reversed with the split. A global vote changed no proposals. This result gives no reason to switch the default.

For a separate eight-task experiment, see [how the comparison with FLAML changed with compute](comparator/README.md).

## What was measured

We used [PMLB](https://github.com/EpistasisLab/pmlb) for 16 historical audits. Each tried standardized logistic regression and three alternatives. Nine selected alternatives improved over the control with an interval above zero, five for histogram boosting and four for extra trees. Four tasks retained logistic regression and three more had inconclusive intervals. No decisive negative votes occurred in this history. A [forced reversal test](../../tests/test_schedule_memory.py) separately exercises activation and rollback.

On 14 additional UCI classification tables each scheduler gets logistic regression plus **one** further model. Development loss determines which forecast goes to audit. The independent solver tries histogram boosting. The challengers can instead try extra trees or a radial kernel approximation. Each comparison below counts each task once, with ties included. A positive gain means lower audit log loss, normalized by the larger of the two losses per task.

| History | Split | Wins / ties / losses | Mean gain | Paired 95% interval | Fit CPU seconds, independent → history |
| --- | --- | --- | ---: | --- | ---: |
| Five neighbors | 181 · primary | 0 / 13 / 1 | −6.55% | [−19.66%, 0%] | 3.89 → 3.90 |
| Five neighbors | 739 · repeat | 1 / 13 / 0 | +2.20% | [0%, +6.59%] | 3.93 → 3.95 |
| Global | 181 | 0 / 14 / 0 | 0% | [0%, 0%] | 3.89 → 3.89 |
| Global | 739 | 0 / 14 / 0 | 0% | [0%, 0%] | 3.93 → 3.93 |

[UCI 336](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) accounts for the entire change. In the first split, trying extra trees left logistic regression in place at 0.02142, while the independent solver selected boosting at 0.00176. In the second, the history arm scored 0.0298 against 0.0430. The near-zero denominator makes the normalized first contrast look large. Two splits of one table are still one task. Ties here often mean identical predictions.

**What if we pay for all four models?** Relative to the two-fit independent choice, the development-selected four-fit search won 4, tied 7 and lost 3 times on the primary split. Its average gain of 5.42% had an interval of [−0.08%, 12.66%]. The second split gave 6 / 7 / 1 and +5.38% [0.88%, 11.36%]. Charges rose to 6.98 CPU seconds on each split. The extra fits are a descriptive comparison at a different budget.

## Limits and replay

These are small, public benchmarks with a random grouped split. The manifest identifies the sources. The [loader](recipes.py) removes semester results from the enrollment task, follow-up time from the clinical records, IDs, two possible churn proxies and the seven columns from which a fault label was constructed. This does not certify availability for real decisions. Dataset aliases, common origins and reuse in earlier literature remain possible.

The study borrows the idea of a portfolio from [auto-sklearn 2.0](https://www.jmlr.org/papers/v23/21-0992.html) and reuse of identical fits from [TabRepo](https://openreview.net/pdf?id=03V2bjfsFC). It tests this specific schedule only. The independent arm is a fixed order, with no live coding agent or external AutoML run. The bootstrap represents variation among these families, conditional on the history. It cannot cover all sources of selection bias.

Run from the checkout with the core dependencies installed. The first command checks the committed report offline. The remaining commands download the 30 tables on request, cache 176 fits, build the history, freeze both policies on both splits, then open the panel. Store the printed receipts separately. Use fresh run directories for independent replications.

```bash
python -m benchmarks.system.auto.history.replay
base=$(mktemp -d)
module=benchmarks.system.auto.history
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m "$module.cache" --download "$base/raw"
python -m "$module.cache" "$base/raw" "$base/fits"
python -m "$module.run" learn "$base/fits" "$base/study" > "$base/learn"
python -m "$module.run" freeze "$base/fits" "$base/study" "$(tail -1 "$base/learn")" > "$base/lock"
python -m "$module.run" judge "$base/fits" "$base/study" "$(tail -1 "$base/lock")" > "$base/decision"
python -m "$module.replay" "$base/study/report.json" "$(tail -1 "$base/decision")"
```

On one Linux CPU thread, preparing the cache took 25.60 s, history 2.99 s, freezing 24.32 s and grading 6.89 s. These stage times exclude downloads and interpreter startup. The table charges each arm for its fits even if cached. Two separate fresh runs reproduced all 176 prediction hashes, scores and decisions. Paths and timing can change receipt hashes.
