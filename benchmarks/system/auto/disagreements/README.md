# Can a rejected model settle a disagreement?

**The extra rule never activated on these 20 tasks.** It made exactly the same predictions as retaining the winner of the next trial. Treating every tie as evidence in favor of a more elaborate system would hide this lack of effect.

[Protocol](PROTOCOL.md) · [Decisions frozen before TEST](https://github.com/moti4k/RigorML/commit/023dd6855b78716d7eae59507c8efc4e3413c9e1) · [All results](results.json) · [Resume a project](../../../../CONTINUE.md#resume-a-search)

We tested one way to use historical errors. Three fixed programs were originally written in [separate Codex sessions](../archive30/authors.json). Two had already competed for the incumbent slot on training folds. Both policies could replace the incumbent with the third program. Only the history policy could additionally use the rejected predictions to test a majority vote. No new agent sessions were compared. The experiment cannot tell us whether reading a failure explanation helps an agent design a better model.

| Accuracy, equal task weight | Previously indexed, 15 tasks | Follow-up by name, 5 tasks |
| --- | ---: | ---: |
| Fixed independent program | 93.43% | 79.02% |
| Incumbent | 93.98% | 83.27% |
| Winner after the next trial | 95.18% | 83.27% |
| Allow voting after a training-fold check | 95.18% | 83.27% |
| Always vote | 94.54% | 82.50% |

The third model displaced the incumbent on three tasks. On FaceAll, voting recovered four training-fold errors and introduced three. A net change of one did not clear the threshold. On TEST, unconditional voting would have added 43 correct predictions out of 1,690. On ACSF1 it would have lost eight out of 100. Changing the threshold now would reuse known outcomes.

Across the groups, unconditional voting won 3/15 and 2/5 times against the next trial winner, tied 3/15 and 0/5 times, and lost 9/15 and 3/5 times. Its mean changes in percentage points were −0.64 and −0.77. Descriptive 95% paired bootstrap intervals were [−1.94, +0.31] and [−2.63, +1.30]. The primary conditional comparison has zero observed variation. An interval from resampling identical decisions cannot establish equivalence on future tasks.

We used the supplied splits of the [UCR archive](https://www.timeseriesclassification.com/). Excluding 87 of 9,696 TEST rows with exact training matches left the same directions, with unconditional changes of −0.68 and −0.80 points. This check cannot exclude shared sources or related tasks. ECG5000 and PigArtPressure were excluded before fitting because each had a class with fewer than three training examples. The five follow-up names were absent as exact words in the base benchmark tree. Authors and pretrained models may know these public datasets.

The 240 fits took 88.64 worker CPU seconds on Linux, including interpreter startup, with zero failed fits. The two policies shared all fits. Both selected a single model for deployment on every task. An active majority would require predictions from all three models. Authoring time, orchestration, evaluation outside the workers and download costs are excluded from this total.

## Verify or repeat

Run `python -m benchmarks.system.auto.disagreements.report` to recompute the comparisons from the public counts. For a full rerun, use the [isolated Linux runner](../roles/runner.py) with its pinned environment and the [listed archives](hashes.txt) in a private folder. Review the programs first. Test labels stay outside the worker. Use two new output paths and retain the digest printed by the first command.

```bash
python -m benchmarks.system.auto.disagreements.study data frozen.json
python -m benchmarks.system.auto.disagreements.study data frozen.json --expect "$digest" --out scores.json
```

Compare the decisions, test counts and prediction hashes with the published files. Timing fields vary and change the local receipt. Retain the old policy unless another mechanism survives a new evaluation.
