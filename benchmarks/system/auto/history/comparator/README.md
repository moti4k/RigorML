# How much does an AutoML comparison depend on the search cap?

[Pre-fit protocol](PROTOCOL.md) · [Data and attribution](data.json) · [Four-trial scores](scores.json) · [Follow-up design](EXTENSION.md) · [Longer search](extended.json)

**The conclusion changed with compute.** A fixed RigorML portfolio beat a four-iteration FLAML run on seven of eight tasks in the primary split. FLAML spent every iteration on LightGBM and used roughly one tenth of the CPU time. In a retrospective follow-up with 40 iterations FLAML tried all four learner families across the panel and won six tasks in both splits. Neither comparison puts the methods on an identical time budget.

## Audit log loss

The eight public UCI datasets are separate from the [30-task history study](../README.md). Each dataset counts once per split. Lower is better. The four-fit arm uses logistic regression, histogram boosting, extra trees and a radial kernel approximation. Its frozen selector retains logistic regression unless development loss improves by more than 0.5%. The other arm uses [FLAML](https://microsoft.github.io/FLAML/docs/reference/automl/automl/) for allocation and selection. Both sides use the same training, selection and audit rows. Grouping holds identical predictor vectors together.

| Task · seed 181 | RigorML four | FLAML four | FLAML forty · follow-up |
| --- | ---: | ---: | ---: |
| Banknote authentication | 0.020454 | 0.245899 | 0.004966 |
| Rice | 0.166742 | 0.252949 | 0.162124 |
| Grid stability | 0.147244 | 0.494437 | 0.133136 |
| Wine | 0.067935 | 0.280143 | 0.023947 |
| Raisin | 0.278418 | 0.334946 | 0.250596 |
| Diagnostic breast data | 0.054586 | 0.225260 | 0.054586 |
| Contraceptive method | 0.965848 | 0.931835 | 0.894665 |
| Mushroom | 0.000031 | 0.175557 | 0.000285 |

| FLAML cap | Split | RigorML wins / ties / losses | Mean normalized gain | 95% paired interval | CPU seconds · portfolio / FLAML |
| --- | --- | --- | ---: | --- | ---: |
| 4 | 181 · primary | 7 / 0 / 1 | +57.6% | [+32.6%, +79.9%] | 2.60 / 0.25 |
| 4 | 739 | 4 / 0 / 4 | +14.4% | [−7.2%, +41.7%] | 2.58 / 0.26 |
| 40 | 181 | 2 / 0 / 6 | −10.1% | [−39.4%, +22.9%] | 2.60 / 3.51 |
| 40 | 739 | 2 / 0 / 6 | −17.6% | [−44.1%, +3.1%] | 2.58 / 2.89 |

Counts use strict comparisons. The diagnostic breast data difference in the first 40-trial row is only 2.8 × 10⁻¹⁶. Treating differences below 10⁻¹² as ties gives **1 / 1 / 6** there. On the primary split, logistic regression alone also beat short FLAML on seven tasks. The headline win count cannot establish a contribution from search. Normalization can give large weight to tiny losses, especially on Mushroom. The two seeds reuse tasks. Intervals describe variation among eight tasks only.

CPU includes per-model preprocessing, search, fitting and predictions. RigorML charges also include file reads and writing forecasts. Both exclude interpreter startup, external audit and orchestration. The first adapter invocation lacked required card metadata and stopped before the first fit. After fixing the unit, observation point, origin and failure cost, all jobs completed. LightGBM emitted feature-name warnings on the numeric arrays. The fit and query arrays use one training-fitted transformer and a checked class order. FLAML scheduling can depend on measured runtime. Reruns may allocate trials differently. No model is deployed or promoted from this comparison.

## Repeat from a checkout

Offline summaries need only the core environment. The full run additionally needs [benchmark dependencies](../../../../../ml_system/requirements-benchmark.txt). The recorded Linux run used the CPU build of XGBoost 2.1.4 as an import dependency. No XGBoost estimator was requested.

```bash
base=benchmarks.system.auto.history.comparator
dir=benchmarks/system/auto/history/comparator
python -m "$base.run" summary "$dir/scores.json" 18ec3e4a47d8e1bbb0f3047133b7f633fbc44f0036ded56022ad2a8bc7f7076d
python -m "$base.extended" summary "$dir/extended.json" b2db812d99d78f36b08f739b66f4f69a0064bd8f15e3c8532734f1f16e5e66db
```

To download the data and repeat both searches, keep the same shell and use fresh output directories. Each phase prints a SHA256 on its last line. The extension compares against the archived portfolio after checking transformed input hashes.

```bash
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m "$base.run" download "$out/raw"
python -m "$base.run" train "$out/raw" "$out/run" > "$out/fit"
lock=$(tail -1 "$out/fit")
python -m "$base.run" grade "$out/run" "$lock" > "$out/grade"
python -m "$base.run" summary "$out/run/scores.json" "$(tail -1 "$out/grade")"
python -m "$base.extended" "$out/run" "$out/extra" "$lock" > "$out/new"
python -m "$base.extended" "$out/run" "$out/extra" "$lock" "$(tail -1 "$out/new")" > "$out/extra-grade"
python -m "$base.extended" summary "$out/extra/extended.json" "$(tail -1 "$out/extra-grade")"
```
