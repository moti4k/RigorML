# When does the second machine help?

On a small [UCI power plant regression task](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant), histogram boosting returned the same pooled RMSE on the local Mac and on the remote Linux CPU. Including startup and the remote connection, the second machine saved 0.116 seconds on the follow-up. GPU CatBoost took longer than CPU CatBoost in this run.

## A split bug that looked like a model difference

We stopped the first comparison. Both hosts read identical CSV bytes, used the same group IDs and had 2,392 rows in each test fold. Yet **6,717 of 9,568 rows changed fold** between the two runs. Sorting tied group sizes in the old split procedure produced different orders on the two systems. We reproduced each assignment from its local sort order. All six initial timing samples were discarded for selection.

Before restarting we kept the task, models and selection rule fixed and replaced the tie order. The [group splitter](../../../../ml_system/auto/group_folds.py) sorts group IDs, orders groups by decreasing count, breaks ties using raw PCG64 keys with seed 85 and falls back to ID order. The lightest fold gets the next group. Auditing the training and validation row digests now gives exact agreement across both machines for every trial. Compare data digests first. Position hashes assume the same ordered input.

## Decisions from the first two folds

The control is standardized Ridge. For each alternative, compute its percentage reduction in RMSE from Ridge in each pilot fold. Use the smaller of the two gains to penalize inconsistent performance. Estimate the next two folds at 125% of the measured pilot wall time rounded up to milliseconds. The [allocator](../../../../ml_system/auto/allocate.py) maximizes total utility with at most one implementation per family, preferring the cheaper portfolio on a tie. This rule values distinct experiments, without a claim about ensemble performance.

| Machine and method | Lower pilot gain | Pilot seconds | Next seconds | Next pooled RMSE ↓ | Selected |
|---|---:|---:|---:|---:|---|
| Mac · Ridge | — | 1.145 | 1.164 | 4.5577 | Control |
| Mac · histogram | 26.96% | 1.553 | 1.523 | 3.2021 | |
| Linux CPU · histogram | 26.96% | 1.448 | 1.407 | 3.2021 | Yes |
| Linux CPU · ExtraTrees | 26.26% | 2.282 | 2.368 | 3.3696 | Yes |
| Linux CPU · CatBoost | 20.34% | 1.376 | 1.401 | 3.5623 | Yes |
| Linux GPU · CatBoost | 19.85% | 1.697 | 1.796 | 3.5703 | |

Both 10 s and 60 s follow-up budgets admitted all three families. This measures a preference within families, leaving the effect of a binding budget open. The six pilot calls cost 9.501 s. After freezing the selection, the three selected calls cost 5.176 s. The separate Ridge control and retrospective check of both unselected routes bring follow-up time to 9.659 s. All figures sum serial wall times, including launch. Raw fit and prediction timings are in [hardware.json](hardware.json).

## Replay

From the repository root, recompute the allocation without any training or network access.

```bash
python -m benchmarks.system.auto.reasoning.allocation
```

To remeasure one route, run [compute.py](compute.py) on the intended machine with a local copy of [data.csv](https://archive.ics.uci.edu/static/public/294/data.csv). The host label is descriptive. It never initiates a connection.

```bash
python -m benchmarks.system.auto.reasoning.compute 294.csv local hist 0 1
```

Use `ridge`, `hist`, `extra`, `cat-cpu` or `cat-gpu` and folds `2 3` for follow-up. One CPU thread per process, one GPU for GPU fits. NumPy 2.5.5, scikit-learn 1.7.2, CatBoost 1.2.8. The fitter groups identical numeric rows via sorted unique IDs. The general CLI uses hashes if an explicit group column is absent. Compare like with like.

These are reused development data and a single run per route. Transport, hardware, differing implementations and runtime noise can all affect this comparison. Recheck on the actual task size before reserving a device.
