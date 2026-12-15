# Which promising models would we have stopped?

[Use the decision tool](../../../../FIDELITY.md) · [Initial protocol](PROTOCOL.md) · [Exploratory extension](LONG.md) · [Files and task panels](panel.json)

The temporal CNN led **3** of 38 development comparisons at 16 updates and **22** at 1,024. The MLP moved from 31 to 8. In one run on DistalPhalanxOutlineCorrect, the fast LSTM ranked 3rd, 7th, 7th, 5th and **1st** at 16, 64, 256, 512 and 1,024 updates. This was the only LSTM endpoint win at 1,024. An architecture name alone was a poor reason to grant extra time.

## First study

We trained 608 trajectories on 19 [UCR tasks](https://www.timeseriesclassification.com/), including synthetic problems. Each task had two random seeds, four architectures, two learning rates and two training fractions. One stratified grouped check split inside TRAIN was shared by both seeds. The quarter sample retained roughly one quarter of fit groups per class. Every cell ran for 256 Adam updates with replacement, batch 16. Normalizing a complete signal and pooling to at most 128 bins assumes offline classification. These results do not cover streaming forecasts or trading.

**Top two of eight versus the full-fit 256-step development winner.** Each row summarizes 38 paired races. Seeds within a task are dependent. Spearman is averaged over races. Material misses cost more than 1% in relative development log loss.

| Fit fraction | Steps | Rank correlation | Winner lost | Material misses |
|---|---:|---:|---:|---:|
| Quarter | 4 | 0.179 | 20 | 18 |
| Quarter | 16 | 0.410 | 11 | 10 |
| Quarter | 64 | 0.607 | 10 | 9 |
| Quarter | 256 | 0.451 | 17 | 16 |
| Full | 4 | 0.167 | 20 | 18 |
| Full | 16 | 0.412 | 13 | 12 |
| Full | 64 | 0.623 | 10 | 8 |

**Fixed choices on TEST.** Each policy used the full fit fraction. Compare mean loss across the two seeds on each dataset, then average the relative differences against exhaustive selection with one vote per dataset. Lower is better. The exhaustive policy picks its winner on the same development split. It has no knowledge of test scores.

| Training policy | Updates per race | Fit CPU seconds across 38 | First 9 tasks | Other 10 tasks |
|---|---:|---:|---:|---:|
| Finish two after 64 | 896 | 74.4 | +3.83% | +28.27% |
| Keep four after 16, three after 64 | 896 | 65.1 | +0.43% | +11.20% |
| Keep one per architecture after 16, three after 64 | 896 | 97.0 | +11.19% | +20.24% |
| Finish all eight | 2,048 | 235.0 | reference | reference |

CPU estimates sum measured prefixes under exact continuation. They exclude validation, save, restore and queue time. The first experiment consumed 472.2 fit CPU seconds including quarter runs. Equal update budgets gave different resource costs.

**Decision.** Retain architecture quotas as an experiment. On the ten replication tasks they beat ordinary successive selection twice, tied seven times and lost once. The mean paired difference in relative loss was +9.04 percentage points. The paired 95% bootstrap interval was −4.55 to +32.33 points (10,000 resamples of tasks, seed 3011). TwoPatterns alone accounted for +109.97 points before averaging. A small sample with one influential task cannot establish an ordering.

The original splits contained exact repeated inputs from TRAIN in the TEST files of MedicalImages (1), Strawberry (1), ElectricDevices (208) and SwedishLeaf (2). The primary analysis kept all tasks. Removing the two affected replication tasks as a sensitivity check gave +11.30 points, interval −5.69 to +40.42. These are familiar public datasets. A genuinely fresh evaluation is still needed.

## Longer training on the same development splits

We replayed 304 full-fit trajectories through 1,024 updates, including the original prefix. All losses at the four earlier checkpoints reproduced exactly. This used another 924.0 fit CPU seconds. TEST stayed closed for this extension, which was specified after the first results.

| Family | Leader at 256 | Leader at 512 | Leader at 1,024 | Better / worse at 1,024 vs 256 |
|---|---:|---:|---:|---:|
| MLP | 17 | 8 | 8 | 26 / 12 |
| CNN | 16 | 23 | 22 | 30 / 8 |
| GRU | 5 | 5 | 7 | 30 / 8 |
| LSTM | 0 | 2 | 1 | 32 / 6 |

The final column compares the better learning rate within each family at each step. A top-two cutoff at 256 missed 12 eventual winners, including six GRUs. All 12 losses exceeded 1% relative. The best development checkpoint over all eight recipes and all six budgets occurred at 64 once, 256 four times, 512 eleven times and 1,024 twenty-two times. This comparison has more opportunities to pick a noisy minimum. No later test improvement is inferred.

## Does a smaller sample work for linear models?

A follow-up used **456 direct ridge solves** on the same TRAIN partitions. We regressed one-hot targets on the trace or its first differences. Four regularization strengths (0.0001, 0.01, 0.1, 1) penalized squared coefficients alongside mean squared vector error. The intercept was unpenalized. The largest absolute normal-equation residual was below 7 × 10⁻¹⁵. This check isolates sample size from incomplete optimization. Its losses have a different scale from neural log loss.

At one quarter of fit groups the best two of eight dropped the eventual full-data winner on **7 of 19 tasks**. The resulting error increase exceeded 1% on five. At half, these counts fell to three and two. Even the fixed level model at penalty 0.1 improved at both transitions on only 15 of 19 tasks.

## What changes under a common CPU limit?

Another exploratory replay gave each policy the same cap per task and seed. All eight methods started with 16 steps in a fixed shuffled order. The next group went to 64 and then 256 in order of development loss at the preceding stage. Unfinished contenders followed in order of their 16-step loss. The direct policy advanced each in turn straight to 256, saving the intermediate checkpoint. Every policy could return to any completed checkpoint. A timeout within a block consumed all remaining time. No future block time or score was available to the choice rule.

Mean **absolute development log loss above the best available checkpoint** from all eight at 16, 64 or 256, averaged over seeds then over the ten replication tasks.

| Which recipes get a separate 64-step ranking? | 1 CPU second | 2 CPU seconds | 4 CPU seconds |
|---|---:|---:|---:|
| None, continue in early order | 0.02846 | 0.01618 | 0.00799 |
| All eight | 0.26561 | 0.06785 | 0.05097 |
| Top four | 0.15517 | 0.05719 | 0.00799 |
| One per architecture | 0.23891 | 0.08948 | 0.00799 |

At one second, training every method through 64 could consume the entire allowance. At four seconds three policies tied on average. These hardware-specific simulations assume zero validation and checkpoint overhead. Both follow-ups used previously inspected tasks and no TEST scores. They motivate checking whether a complete comparison can fit before adding a stage. Neither changes the default.

## Reproduce

For both follow-ups, run `python -m benchmarks.system.auto.fidelity.sensitivity`. Refit the linear models with `python -m benchmarks.system.auto.fidelity.ridge RAW` after downloading the archives.

Run `python -m benchmarks.system.auto.fidelity.report` with the repository's scientific dependencies. It verifies all four archived receipts, the linked protocols and selection code and recomputes the tables without downloading data. The separate `exploratory_pooled` analysis measures early-ranking errors after averaging seed scores within each task.

To repeat training, use a fresh directory, a CPU build of PyTorch 2.8.0 and the repository dependencies. The archive used NumPy 2.5.5. Respect the source terms for each dataset. This repository distributes scores, timings, fingerprints and code only. Timings and therefore new file hashes will vary. Inspect and retain each receipt before the next step.

```bash
d=$(mktemp -d)
m=benchmarks.system.auto.fidelity
python -m "$m.fit" "$d/raw" "$d/run" --download --jobs 2
curves=$(python -c 'from ml_system.auto.seal import sha; import sys; print(sha(sys.argv[1]))' "$d/run/curves.json")
chosen=$(python -m "$m.choose" "$d/run" --expect "$curves")
python -m "$m.grade" "$d/raw" "$d/run" --expect "$chosen"
python -m "$m.longer" "$d/raw" "$d/run/curves.json" "$d/run/long.json" --expect "$curves" --jobs 2
```

`report` replays the committed study. A fresh study needs its own pinned files. Do not overwrite the original with a new run.
