# Can early curves tell us which run to continue?

[Use the forecaster](../../../../HORIZON.md) · [Registered design](PROTOCOL.md) · [Original 19 tasks](../fidelity/README.md) · [Follow-up on tabular data](lcbench/README.md)

**Decision — retain the current validation ranking as a control.** The forecast had the lowest mean test log loss at eight CPU seconds. Three datasets improved, ten tied and three got worse. Removing the largest single win reversed the mean. This study did not qualify the forecast for automatic allocation.

## Transfer across datasets

Use 19 tasks as historical data. Train eight candidates per seed on 16 additional [time-series classification datasets](https://www.timeseriesclassification.com/results.php). See the [dataset digests](panel.json). They cover fixed and variable lengths and include a financial classification dataset. All observations are complete traces. The models cannot be interpreted as online trading strategies.

The experiment measured 256 full learning trajectories and 1,024 resumable blocks. Keep identical transformed signals together in the TRAIN split. Use a single check fold for both seeds. The check part of Mallat represented seven of eight classes. Keep it in the analysis. Retain the best checkpoint seen within the budget. The main comparison averages the two TEST log losses for each dataset before averaging over datasets. Lower is better.

| CPU cap per seed | No elimination | Two then one | Rank at 64 | Forecast |
|---|---:|---:|---:|---:|
| 4 seconds | 1.423580 | 1.153535 | **1.144194** | 1.145630 |
| **8 seconds** | 1.228502 | 1.158306 | 1.150126 | **1.122737** |
| 16 seconds | 1.171473 | 1.158306 | 1.099215 | **1.095810** |

The primary mean difference against Rank was −0.02739 log loss, paired 95% bootstrap interval [−0.09568, +0.01410]. The median was zero. In GestureMidAirD1, Forecast reached the fast LSTM at 1,024 updates on both seeds. Rank spent time on a GRU block that could not finish. Forecast gained 0.49494 on that task. Excluding it descriptively gives +0.00378 loss over the other 15 tasks. AllGestureWiimoteX regressed by 0.08596, above the predeclared 0.05 ceiling. In one seed a lower check loss on the GRU displaced a CNN with better TEST performance.

Five tasks contained exact TRAIN/TEST overlaps before or after preprocessing, across 20 TEST examples. Excluding those examples gave −0.02686, interval [−0.09507, +0.01470]. Development Brier error was 0.21705 against 0.22062 for a recipe's historical frequency. A slightly better probability estimate did not establish reliable test quality.

## What was paid for

The cap is a replay of measured CPU blocks. All pilots completed. At the primary cap, the two-then-one policy used 2.99 seconds on average and left the rest unused. Other policies reached the 8-second limit. Each includes a 50 ms scheduler allowance. The largest measured decision was 5.28 ms. Across the collected curves, preparation took 2.61 CPU seconds, setup and restore 1.16, optimization 820.23, checks 2.16 and save plus hashing 0.83. The independent audit took 5.85 additional seconds. Imports, the separate parity run, dataset download and the historical study sit outside this accounting. All eight resumed models on the first task reproduced all checkpoint losses exactly in the uninterrupted comparison.

## Replay

The [archived inputs](curves.json), [choices](selected.json) and [grades](audit.json) are bound by [receipts](receipts.json). From the repository root, recompute decisions from the permitted prefixes and score the policies without Torch or network access.

```bash
python -m benchmarks.system.auto.horizon.report
```

For new training use the repository's scientific requirements, CPU PyTorch 2.8.0 and data you are entitled to use. The original source archives and model weights are excluded from the repository. Keep new receipts in a private folder. The first command prints the curve receipt on the final line. Inspect it and the resulting decisions before moving between phases.

```bash
d=$(mktemp -d)
m=benchmarks.system.auto.horizon
python -m "$m.collect" "$d/raw" "$d/trial" --download --jobs 2
curves=$(python -c 'from ml_system.auto.seal import sha; import sys; print(sha(sys.argv[1]))' "$d/trial/curves.json")
choices=$(python -m "$m.policy" "$d/trial" --expect "$curves")
python -m "$m.grade" "$d/raw" "$d/trial" --expect "$choices"
```

Re-measuring on another CPU can change cost, choices and results. The report command replays the pinned study, including the original costs. It verifies the recorded choices and aggregate scores. Rechecking inference requires the original training files and weights.
