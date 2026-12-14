# Which prediction rule should the agent try?

Match the rule to the evaluation metric before fitting. The [investigation report](INVESTIGATION.md) suggests a challenger for supported CSV objectives when the audit is clear and the user has not requested source exclusions. The original `solve` default stays in place. Use a fresh directory per strategy.

| Objective | First comparison | What could go wrong |
|---|---|---|
| Probability quality, log loss | `--strategy calibrated` saves the unscaled stack, pooled temperature and transfer control | A few more confident wrong answers can erase the gain |
| F1, accuracy, ranking or regression | `--strategy resampled` averages decisions over resampled development units | F1 needs a threshold chosen inside development. Check the actual operating point |
| A different metric | Implement and test its scorer first | A surrogate can reverse the order |

## C105 · Does every fold need to agree?

[Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) changes confidence. We tried a stricter rule on twelve [PMLB](https://github.com/EpistasisLab/pmlb) classification datasets. Fix 32 ensemble votes. Fit a scalar temperature on each development fold. When all prefer sharpening or all prefer softening, use the optimum closest to one. Keep the unscaled probabilities if the direction differs or a fold loses. The folds share ensemble selection history. Their agreement is a diagnostic.

Each task used two seeds, three folds and three final fits per seed. Duplicate input rows shared a split group. Every output was frozen before grading. The 8,777 held predictions count repeated evaluations. The table averages within each task first. Positive values mean lower held log loss for the challenger. Intervals use 10,000 paired task bootstrap draws.

| Challenger vs reference | Wins / ties / losses | Mean gain | 95% interval |
|---|---:|---:|---:|
| Fold agreement vs pooled calibration, primary | 4 / 0 / 8 | −0.000411 | [−0.001030, +0.000241] |
| Fold agreement vs raw vote | 8 / 4 / 0 | +0.007233 | [+0.003095, +0.011831] |
| Pooled calibration vs raw vote, secondary | 10 / 0 / 2 | +0.007644 | [+0.003294, +0.012366] |
| Pooled calibration vs transfer, secondary | 11 / 0 / 1 | +0.005357 | [+0.002641, +0.008288] |

All class decisions stayed fixed. The biggest regression from the agreement rule relative to pooled scaling occurred on dermatology (0.002478). The veto remains available for study as `--strategy consensus`. [Frozen design](consensus-c105.json) · [Per-split scores and hashes](consensus-results.json)

## C106 · Ordinary Codex choosing from a menu

We replayed the two [archived Codex choices](DECISION.md) on each of 45 splits. The rule used calibrated stacking for log loss and resampling otherwise. Both sides shared the same 12 pipeline fits. Codex saw score tables. RigorML used individual out-of-fold predictions. We checked forecast hashes, averaged the two Codex **scores** within split, averaged split scores per task and resampled 30 whole sources.

| Metric | Wins / ties / losses vs Codex |
|---|---:|
| Log loss | 6 / 0 / 1 |
| F1 | 1 / 0 / 3 |
| Accuracy | 0 / 4 / 0 |
| ROC AUC | 2 / 0 / 1 |
| Average precision | 0 / 0 / 1 |
| RMSE | 4 / 0 / 4 |
| RMSLE | 3 / 0 / 1 |
| Log RMSE | 0 / 0 / 1 |
| **Overall** | **16 / 4 / 12** |

Net wins per task were +0.125 with a 95% interval of [−0.188, +0.438]. The same policy scored 19/4/9 against the existing transfer rule. These results informed the policy. This is retrospective evidence about one decision in a pipeline. A blind comparison of agents solving fresh tasks remains open. [All 32 tasks](metric-c106.json)

The [F1 follow-up](F1.md) changed only the cutoff on six of these splits. It improved two tasks, lost two and retained the control.

## Reproduce

Run from the checkout with the core dependencies installed. C105 needs a supported strict sandbox and downloads verified archives. Keep previous sealed runs on their original Git revision because their receipts bind the source files.

```bash
python -m benchmarks.system.consensus_study /tmp/study105 --workers 2
python -m benchmarks.system.consensus_study /tmp/study105 --grade /tmp/graded105.json
python -m benchmarks.system.metric_report
python -m unittest benchmarks.system.tests.test_metric_policy
```
