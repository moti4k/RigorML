# Should AutoML run alone or join the ensemble?

[Design fixed before scoring](PROTOCOL.md) · [Data and exclusions](data.json) · [All predictions’ scores and costs](scores.json) · [Run the example](../../../../RESEARCH.md#combine-models)

**Keep both options.** On 20 additional classification tables the hybrid beat FLAML 15 times on the primary split and eight times on the repeat. Both paired intervals include zero. The hybrid improved on the previous four-model selection recipe in both runs and spent roughly six times as much CPU. This study leaves the default `auto mix` policy unchanged.

## What was measured

Each policy had four CPU seconds per task, one Linux core at a time. CPU columns sum 20 tasks. The mean log loss gives each table equal weight and lower is better. The repeat uses the same tables with another split seed.

| Policy | Mean loss, 181 | CPU seconds | Mean loss, 739 | CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| [Arena 1.8.0](https://github.com/moti4k/RigorML/tree/v1.8.0/ml_system/arena) | 0.42448 | 21.36 | 0.41055 | 21.55 |
| [Previous selector](https://github.com/moti4k/RigorML/commit/699f9c9) | 0.42117 | 9.76 | 0.43130 | 10.02 |
| FLAML 2.3.6 alone | 0.40909 | 58.66 | 0.38391 | 57.22 |
| Four local fits and FLAML, learned weights | **0.37553** | 60.83 | **0.38345** | 59.72 |

The primary comparison uses a different summary. Within each table compute `(reference loss − trial loss) / max(reference loss, trial loss)`, using zero if both vanish. Average over tables. Positive favors the trial. A difference of 0.001 from near zero can count more here than a difference of 0.05 on a hard problem. The raw means above and this relative comparison therefore need separate interpretation.

| Trial vs reference | Wins / ties / losses, 181 | Mean and 95% interval | W / T / L, 739 | Mean and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| **Hybrid vs FLAML** | 15 / 0 / 5 | +7.35% [−6.66, +18.86] | 8 / 0 / 12 | −4.22% [−15.54, +3.05] |
| Hybrid vs previous selector | 17 / 0 / 3 | +12.51% [+3.14, +23.95] | 13 / 1 / 6 | +13.02% [+1.98, +26.15] |
| Hybrid vs Arena 1.8.0 | 15 / 0 / 5 | +16.72% [+3.76, +31.18] | 10 / 1 / 9 | +13.61% [+2.20, +27.31] |
| Add the external forecast to the same local stack | 15 / 0 / 5 | +8.93% [−0.51, +20.67] | 13 / 1 / 6 | +9.55% [−0.64, +22.58] |
| Hybrid vs choosing one of the same five | 15 / 1 / 4 | −0.11% [−12.25, +8.45] | 10 / 2 / 8 | −2.93% [−14.60, +4.64] |
| Local stack vs bootstrap vote on identical forecasts | 11 / 2 / 7 | +1.47% [+0.08, +3.78] | 8 / 4 / 8 | +0.55% [−0.76, +2.16] |

Intervals use 10,000 paired resamples of tables. The secondary comparisons are exploratory. Each seed has 20 observations. The results describe these policies and their budgets on small, public [PMLB tables](https://github.com/EpistasisLab/pmlb). Other tasks, live agent performance, leaderboard rank, execution speed on other hardware and financial returns remain untested here.

## What the extra computation bought

The hybrid fits logistic regression, histogram boosting, Extra Trees and a radial kernel approximation. It gives [FLAML](https://microsoft.github.io/FLAML/docs/reference/automl/automl/) the first half of the checking groups to tune one more forecast. Only the remaining groups determine nonnegative weights. Standalone FLAML gets the full checking sample and starts with more time. The comparison against the same local stack isolates adding the forecast. The comparison against the best development model isolates combining the forecasts. On `monk2`, the hybrid assigned essentially all weight to the external model on both splits.

The [ensemble selection study](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf) motivated the single-model check. The [AutoML benchmark](https://openml.github.io/automlbenchmark/) and [TabArena](https://arxiv.org/abs/2506.16791) informed the cost reporting. This is a separate protocol. CPU timing includes writing forecasts and computing diagnostics. Imports, shared masking and grading are excluded. The archive also records full child elapsed times including startup. Runtime-sensitive searches can choose different models on a rerun.

**Retry before scoring.** The first attempt failed on `yeast` at seed 739 because a tuning slice lacked a fit class. Both FLAML calls now specify the estimator’s full class order in log loss. The entire panel was rerun before opening any scores. All 160 final runs finished within the cap. No candidate was omitted. The common worker receives placeholder audit labels. This separation assumes trusted code on a shared filesystem.

## A misleading improvement on one easy problem

In `xd6` the original penalty assigned histogram boosting 38% and 31% of the weight even though the external candidate was already almost perfect. The hybrid losses of 0.001600 and 0.004547 compare with 0.000047 and 0.000016 for its external component. After seeing this result we [scaled the penalty](diagnosis.py) by the best development loss capped at one, keeping every prediction fixed.

The [exploratory replay](scaled.json) restored the external forecast on `xd6`. The average relative change was +4.06% and +5.10%. Excluding `xd6` gives **−0.84% and +0.12%**. That is poor evidence for changing the general rule. Evaluate any follow-up policy on fresh tasks.

## Reproduce

From a checkout with the core Python dependencies, verify the archived report, recover the pre-score receipt and recompute the comparisons offline.

```bash
python -m benchmarks.system.auto.compute.replay
```

This checks recorded outcomes and arithmetic. A fresh run regenerates individual forecasts. For a full refit use Linux, Python 3.12, an available CPU, the tagged source and [benchmark dependencies](../../../../ml_system/requirements-benchmark.txt). The recorded CPU installation used the CPU build of XGBoost 2.1.4. XGBoost is outside the learner list. Review upstream use terms before downloading.

```bash
set -e
out=$(mktemp -d)
mod=benchmarks.system.auto.compute.run
python -m "$mod" download "$out/raw"
mkdir "$out/legacy"
git archive v1.8.0 ml_system | tar -xf - -C "$out/legacy"
python -m "$mod" train "$out/raw" "$out/run" "$out/legacy" > "$out/training"
panel=$(tail -1 "$out/training")
score=$(python -m "$mod" audit "$out/raw" "$out/run" --expect "$panel")
python -m "$mod" summary "$out/run/scores.json" --expect "$score"
```

Add `--cores 2 3 4 5 6 7` to `train` only if those cores are available. Each core handles a separate task at a time. Keep both receipts outside the run directory. The [post hoc script](diagnosis.py) requires the exact original run directory and its forecasts. The public archive contains scores, weights, input hashes, timings and forecast hashes. It excludes row data and individual predictions.
