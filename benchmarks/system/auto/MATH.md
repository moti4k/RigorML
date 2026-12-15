# When should an extra feature change a model?

[Probe design](../../../SCIENCE.md) · [Decision and score ledger](math-panel.json) · [Frozen inputs](pmlb.json) · [Independent sessions](forward/README.md)

**An unconditional correction often damaged the stronger reference.** We fixed one single-feature correction and one joint correction on search rows. The reference was either a linear predictor or externally supplied histogram boosting. We compared three decision rules against keeping that same reference. No agent chose among these forecasts.

| Reference | Rule | Changed splits / 48 | Improved tasks | Ties | Worse tasks |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear | Always use the pair | 48 | 11 | 0 | 5 |
| Linear | Development gain | 38 | 12 | 1 | 3 |
| Linear | Both statistical screens and gain | 10 | 5 | 11 | 0 |
| Boosting | Always use the pair | 48 | 6 | 0 | 10 |
| Boosting | Development gain | 21 | 6 | 5 | 5 |
| Boosting | Both statistical screens and gain | 0 | 0 | 16 | 0 |

**The two checks answer different questions.** An input can carry information conditional on a coarse forecast even when a proposed correction hurts. A beneficial mean may also come from a few hard observations. The strict rule requires an adjusted conditional test and an adjusted win-frequency test, as well as the metric margin. It never altered the boosted reference in this study. Those 16 ties are inherited controls. This can miss gains. No default predictor changed.

For example, against boosting, selection on a development gain reduced error by 5.41% on `609_fri_c0_1000_5` and increased it by 14.19% on `ionosphere`. Against the linear fit it increased loss by 11.27% on `biomed`. No change was chosen after reading these audit results.

## What was locked?

We reused the [16 PMLB families](OPEN.md) with three new split seeds per dataset, the same identifier exclusions. The splits share observations with earlier work. Four datasets use RMSE and twelve use log loss. The selection uses search and check only. In each of 96 cases the full development report and all three choices were saved before grading. The second pass reproduced the report and selections exactly before predicting internal audit rows. The original lock begins `f197be268389`. The current runner omits a single unused `import json` line from the registered runner. For exact source reconstruction it followed `from collections import Counter`. Under the working environment, selection took 15.52 s and replay including selection and audit took 19.57 s on the Linux worker.

- Development gain selects the highest reduction above 0.5%, retaining the reference otherwise. The stricter rule first restricts eligible proposals to `replicate`. Neither model is refit on check rows.
- Within each task we average the three relative reductions `1 − proposed loss / reference loss` and count one win, tie or loss, using tolerance 1e-10. No raw average mixes log loss and RMSE.
- The information test uses 499 random permutations. Thirty of the 96 cases had repeated checking units and therefore no IID tests. The Holm family is local to each probe, with no across-dataset significance claim. Small samples and repeated task families limit transfer. One score table cannot estimate the system's impact on a coding agent.

## Known-answer tests

[The fixture](math_controls.py) makes 100 independent seeds for each case, 750 observations per seed and 199 permutations. Entries count runs in which at least one proposal passed the named check. The last column requires a single proposal passing all criteria.

| Simulated case | Conditional information | Development margin | Recommend replication |
| --- | ---: | ---: | ---: |
| Independent labels | 3 | 23 | 0 |
| Redundant proxy of the supplied risk | 3 | 28 | 0 |
| Interaction with weak marginals | 100 | 100 | 100 |
| Same interaction, sign reverses on check | 100 | 13 | 0 |

The fourth row is a falsification test. Information survives a reversal of direction. The learned correction fails. These deliberately simple simulations do not guarantee error control on a new dataset.

## Reproduce

```bash
python -m benchmarks.system.auto.math_controls
python -m benchmarks.system.auto.math_review
python -m benchmarks.system.auto.transfer fetch .rigorml-runs/pmlb
python -m benchmarks.system.auto.math_trial .rigorml-runs/pmlb .rigorml-runs/math
python -m benchmarks.system.auto.math_trial .rigorml-runs/pmlb .rigorml-runs/math --expect PRINTED_LOCK
```

The first two commands use local inputs. The third downloads the hash-checked public datasets. Retain the last line from your own registration. Runtime and numerical libraries affect receipts. The review checks the registered development record, coverage, choices and score arithmetic. Recomputing predictions requires the full trial.
