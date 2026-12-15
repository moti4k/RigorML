# How much training time does a batch probe save?

**On three short CPU jobs the probes cost more than they saved.** Batch 256 produced the fastest fit in each case. With the same number of epochs it also lost to batch 64 on all three validation metrics. A performance forecast alone is a poor reason to change an optimizer.

[Use the API](../../../STUDIO.md#choose-a-batch-for-a-custom-trainer) · [Measured times](calibration.json) · [Follow-up on different splits](quality.json)

## Speed experiment

A short digits run with 32 hidden units served as a development check. Before trying the three configurations below we set the probe lengths, candidate batches, 90 second time budget including probes, 1 GiB RAM budget and acceptance criteria. The trainer created a new model with a fixed seed for each probe and for each full run. Each step included one epoch and a development loss. The probe measured three of 24 epochs. A separate set of full refits at every size checked the choice and the final loss.

| Workload | Selected | Predicted / actual fit, s | Probe cost, s | Peak with headroom / observed, GiB | Loss at selected / at 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits, 128 hidden units | 256 | 0.096 / 0.108 | 0.111 | 0.231 / 0.192 | 0.2835 / 0.1521 |
| Synthetic binary, 72 units | 256 | 0.115 / 0.125 | 0.149 | 0.233 / 0.194 | 0.1873 / 0.1291 |
| Synthetic regression, 64 units | 256 | 0.082 / 0.084 | 0.116 | 0.233 / 0.194 | 0.0932 / 0.0357 |

The median absolute relative fit-time error was 7.54% against a 35% ceiling. All three sampled peaks fit the projection with 20% reserve. The selected size was within 30% of the fastest full refit on all three workloads, with two required. Timing excludes initial imports and dataset loading. Adding probe time raised the total above a single fixed-64 refit on every task. For short runs with a reliable reference, keep the reference and skip the pilot.

## Prioritize validation instead

After observing these losses we tested a separate rule on a new split of digits and regenerated tables. The same three families and architectures were used. Choose the smallest validation loss after three probe epochs, then break ties by speed. We fixed a zero tolerance before this second run. All three selected batch 16.

| Workload | Chosen loss | Loss at 64 | Fastest loss (256) | Fit time relative to fastest |
| --- | ---: | ---: | ---: | ---: |
| Digits, log loss | **0.1002** | 0.1535 | 0.3365 | 2.77× |
| Binary, log loss | 0.1380 | **0.1247** | 0.1786 | 3.80× |
| Regression, MSE | **0.0210** | 0.0307 | 0.0746 | 4.19× |

One reversal remained against the fixed reference. The median time error was 17.37%. At a fixed epoch count, smaller batches take more optimizer steps. Slower convergence at first may still win later. Compare at the appropriate unit of work for your task. Do not select or report test performance on this validation split. All losses here use the same development split within a workload.

## Reproduce

Install the [pinned numerical dependencies](../../../ml_system/requirements.txt) and [Studio requirements](../../../ml_system/studio/requirements.txt). Run at the checkout root.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.system.studio.calibration
python -m benchmarks.system.studio.calibration --quality
```

Costs are one observation per machine and configuration, with operating system noise. The first receipt retains the original speed-only implementation hash. The current version has an explicit goal and can run both protocols. Each script repeats all three configurations for measurement and does more work than a normal pilot. The bundled scenarios are tiny, single-threaded CPU jobs on Linux. No GPU-memory, multi-node or long-run forecast accuracy is established.
