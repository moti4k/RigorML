# Does remembering a losing fold help choose the next experiment?

**Keep the diagnostic optional.** Across eleven classification tasks, the history rule beat the simpler class-weight experiment on three, tied on five and lost on three. It gained 0.10 percentage points on average. The descriptive paired interval ranges from −0.32 to +0.56 points.

[Protocol](PROTOCOL.md) · [Frozen choices before audit](https://github.com/moti4k/RigorML/commit/e6544a88df0eb345125b19f4363a9dc028dbee03) · [Held scores](results.json) · [Use a loss study](../../../../CONTINUE.md#investigate-a-loss)

We tested one explicit decision rule on [previously used PMLB tables](../pmlb.json). Ionosphere inspired it and stays out of the comparison. Two existing models competed on training folds. Each strategy could try one improvement to the stronger model. The history rule checked whether a radial SVM had ever lost to logistic regression on a fold and whether recall of less prevalent classes on the winning model lagged by at least 10 points. With both conditions it tried balancing class weights. Otherwise it tried stronger regularization. The candidate had to beat the incumbent on pooled out-of-fold balanced accuracy. The specific cause of a fold loss remains uncertain.

| Next experiment | Mean held balanced accuracy | History wins / ties / losses |
| --- | ---: | ---: |
| Keep the incumbent | 81.65% | 3 / 7 / 1 |
| Reduce C to 0.25 | 81.39% | 4 / 7 / 0 |
| Balance class weights | 82.88% | 3 / 5 / 3 |
| Use both observations | 82.98% | reference |

Each task contributes the mean of two grouped outer splits. Against the predeclared reduced-C comparison the mean gain was 1.59 points [0.14, 3.46]. Most of it came from haberman and new_thyroid. Using class weights as the fixed alternative largely removed this apparent gain. Against the incumbent the change was 1.33 points [−0.10, 3.29]. Intervals resample tasks, with no adjustment for multiple comparisons.

**Exploratory removal of the loss condition.** After scoring, we replayed the same choices using just the incumbent's recall gap. Adding the loss condition changed two of 22 decisions. It helped new_thyroid and hurt sonar. The mean advantage was 0.04 points. The comparison uses the same known tasks. It does not show that reading an explanation improves an agent's reasoning.

## Execution

The benchmark uses separate CLI processes to save a proposal, recover it and attach a development conclusion. It never interprets arbitrary notes as commands. The diagnostic determines the choice before either alternative is fitted. Both controls are fitted for the comparison, and identical fits are shared. Seventeen of 22 comparisons had a losing radial fold. The history rule tried weighting ten times. A recorded conclusion concerns the development prediction only. No ranking or automatic selection policy was changed in the product.

The full run including Ionosphere used 384 development fits and 41 final refits, 1.87 and 0.27 CPU seconds inside the measured model blocks. Review subprocesses took 5.69 wall seconds. Entire commands took 10.20 and 2.10 wall seconds on a single-thread Linux setup. The repeat shares the same datasets. There are no new agent calls.

Run `python -m benchmarks.system.auto.loss_review.report` for a local verification of the released choices and counts. To refit with permitted [inputs](../transfer.py), run from this checkout with an empty output path. The data folder must contain all 16 pinned TSV archives. Keep private snapshots and digests outside the project. Set `digest` to the last line of the first command.

```bash
python -m benchmarks.system.auto.loss_review.study ../data ../run
python -m benchmarks.system.auto.loss_review.study ../data ../run --expect "$digest"
```

Compare model decisions, held scores and split hashes. Timing fields change the receipt between runs. Check original task coverage and deployment conditions before attempting a similar test.
