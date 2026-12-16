# When should an alternative replace the current model?

On two sets of multivariate tasks, a three-fold training comparison avoided some costly mistakes. **It also cost 6 to 8 times as much CPU as fitting the independent program alone.** The corrected comparison had a 95% interval touching zero on both sets. Keep the extra work optional.

[First protocol](protocol.json) · [Frozen choices](frozen.json) · [Replication](repeat.json) · [Second choices](frozen2.json) · [Use your own OOF predictions](../../../../CONTINUE.md#compare-predictions)

## Results

Each task gets one vote. The unit is accuracy on the supplied test set. CPU seconds sum all fits needed by each policy. The two fixed programs had the same per-fit budget. Selection incurs extra fits. The two panels contain different tasks and their accuracy levels should be read separately.

| Method | First 10 | CPU s | Next 5 | CPU s |
| --- | ---: | ---: | ---: | ---: |
| Independent archived program | 81.62% | 5.25 | 50.63% | 3.85 |
| Always use the guide program | 84.52% | 5.53 | 49.53% | 9.01 |
| **Consider the guide program using training folds** | **84.34%** | **33.82** | **52.87%** | **31.43** |
| Channel moments alone | 81.92% | 0.74 | 44.99% | 2.48 |
| Consider channel moments using training folds | 82.62% | 18.88 | 52.78% | 15.46 |
| Consider both alternatives | 85.06% | 34.37 | 53.65% | 34.42 |

The primary comparison switched on five of ten tasks, with three wins and seven ties overall. On the next five it switched twice, with two wins and three ties. Paired 95% intervals in percentage points were [0, 6.26] and [0, 4.97]. Excluding the related SelfRegulationSCP2 task, the follow-up gain was 2.79 points on four tasks. The second sample is especially small. Inspect the [first](strict.json) and [second](strict2.json) calculations. Two gains on HandMovementDirection and SelfRegulationSCP1 accounted for most of the first average. On StandWalkJump always replacing the independent program lost two of fifteen test predictions in net accuracy.

The best mean in each panel came from considering both alternatives. That secondary comparison lost 3.29 points on RacketSports. There was no correction for exploring several policies. No policy is enabled by default.

### A boundary error changed the first result

The [original training lock](https://github.com/moti4k/RigorML/commit/0a5d333243e0e0756526285504a6dd059d276b60) and [replication lock](https://github.com/moti4k/RigorML/commit/2fdbc15decf8de9848e2b49d915410f022b070ac) preceded their respective test runs. The driver calculated the strict comparison in floating point. On ERing the alternative corrected exactly one error among 30 training examples. Rounding let it through at equality. The [as-run mean](summary.json) was 84.42% with four wins. The [second run](summary2.json) was unaffected.

The corrected results above are a retrospective calculation on the same saved predictions. With `b` improvements and `w` regressions, per-unit differences are −1, 0 or 1. Comparing the positive mean with one sample standard error simplifies to `b > w` and `(b - w)² > b + w`. The [project diagnostic](../../../../ml_system/auto/paired_oof.py) uses integers. This is a selection heuristic. Shared training folds and correlated recordings make the row-wise standard error unsuitable for a significance claim.

## What was measured

- We reused [two programs](../archive30/authors.json) previously written by Codex under the [same author limits](../archive30/registry.json). Both received the same series with channels concatenated in file order. The original task concerned shorter univariate series. We measured transfer of fixed programs, with no new agent calls. Model exposure to public tasks is unknown.
- The [third program](moments.txt) compares channel means, scales and lagged cross-products of standardized levels and increments using kernel ridge regression. It trades temporal position for relationships across channels. Related work on [augmented covariance](https://arxiv.org/abs/2302.04508) motivates examining time delays. This implementation uses a different estimator. The improvement of a portfolio cannot isolate a particular feature.
- We selected two convenience samples from the [UEA archive](https://arxiv.org/abs/1811.00075). The datasets had no prior exact-name match in the system studies at selection. Splits are the supplied ones. Inner folds use stratified rows. Where participants or sessions recur, these scores cannot establish transfer to new subjects.
- Linux ran 180 fits with one CPU, at most 15 CPU seconds and 3 GiB per fit. No failed fits. Total measured worker CPU was 81.88 seconds including imports. This excludes orchestration, downloads and prior authorship. Shared fits count once in this total. [First counts and prediction hashes](results.json) · [Follow-up counts and hashes](results2.json).

## Verify

Run from the checkout. The default report reconstructs the historical choices. Use `--exact` for corrected arithmetic. Add `--repeat --independent` to restrict the second panel to the four unrelated task IDs.

```bash
m=benchmarks.system.auto.multichannel
python -m "$m.audit" --exact
python -m "$m.audit" --repeat --exact
```

For refits use the [isolated Linux runner](../roles/runner.py) with standalone Python 3.12, a pinned environment and bubblewrap. Review the code first. Use a fresh private directory. Download only where permitted. The repository contains no raw recordings.

```bash
set -eu
m=benchmarks.system.auto.multichannel
d=$(mktemp -d)
for panel in study repeat
do
  r="$d/$panel"
  mkdir "$r"
  python -m "$m.$panel" "$r/raw" --download
  python -m "$m.$panel" "$r/raw" --freeze "$r/train.json" > "$r/lock"
  python -m "$m.$panel" "$r/raw" --grade "$r/train.json" --expect "$(tail -1 "$r/lock")" --out "$r/test.json"
  flag=""
  if [ "$panel" = repeat ]; then flag=--repeat; fi
  python -m "$m.audit" $flag --replay "$r/raw" "$r/train.json" "$r/test.json" --exact
done
```

Replay checks the raw archive hashes, target rows, split indices, choices, prediction hashes and counts. Timings can vary. The comparison prints the published costs. The original driver remains frozen so the numerical boundary can be reproduced.
