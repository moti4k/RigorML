# Does more compute help?

[Protocol](PROTOCOL.md) · [Paired scores](results.json) · [Three extra slots](extra-results.json) · [GPU](cuda-results.json) · [Order books](market-results.json) · [Frozen choices](locks/)

**Six wins and four losses at the same proposal cap.** On 27 development tasks, exchanging three ordinary proposals for an out-of-fold ensemble cost 2.76 times the aggregate CPU of the standard eight-proposal search. The difference in quality was concentrated in a few tasks. There is no basis here for automatically choosing the most expensive run on every problem.

| Strategy | CPU seconds across 53 splits | Wins vs Card 8 | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| Card 8 | 70.03 | — | — | — |
| Quality 8 | 193.30 | 6 | 17 | 4 |
| Quality 11, exploratory | 206.89 | 6 | 18 | 3 |

The primary study also measured Fast (35.76 CPU seconds) and Card 5 (59.87). Quality 8 vs Fast scored 10/13/4. The split average within a task gets one vote. We report numerical ties within 1e-10 here. This differs from thresholds used for cross-study summaries. CPU seconds count process time inside each search including the refits. They exclude imports, file preparation, scoring and waiting for a worker. Eight CPU processes ran different cases concurrently, each with a single native thread.

- On `vowel`, mean log loss fell from 0.45347 to 0.38402. On `spectf` it fell from 0.51772 to 0.44732. On `parity5+5` it rose from 0.70882 to 0.71530. Small losses also occurred on `credit_approval_germany` and `yeast`.
- On Seoul, the sixth ordinary trial supplied the useful curve correction. A cap of eight left five ordinary slots in Quality. RMSE rose from 130.38 to 140.61. Card 5 also scored 140.61. **After looking at this outcome** we repeated Quality with 11 slots, restoring 130.38. This is a diagnosis on reused data. Validate the choice on fresh series before adopting it.
- Repeating the separate digits example with one and three fold processes gave the same selected predictions. Search times were 6.45 and 5.76 seconds in one pair. This is a parity check with startup overhead, too small for a speed claim.

## GPU batch selection

With an RTX 4080 SUPER and PyTorch 2.8.0+cu128, we trained a small network on scikit-learn handwritten digits. Each policy tried three batch sizes for five epochs each, then refit from scratch for 40 epochs. Three group splits were shared by both policies. Audit scores were computed after all six choices had been saved.

| Pilot criterion | Batch on all splits | Mean held-out log loss | Mean fit seconds | Mean probes plus fit |
| --- | ---: | ---: | ---: | ---: |
| Training speed | 512 | 0.20117 | 0.075 | 0.833 |
| Lowest validation loss | 32 | 0.11111 | 0.507 | 1.121 |

The smaller batch won on all three seeds. It also took more optimizer updates per epoch. This is one small dataset with overlapping splits. Import, data loading and startup times are outside the pilot timer. PyTorch reserved 22–24 MiB at peak during the final fits, excluding GPU context and other allocators. A throughput decision can be appropriate when solution quality is interchangeable.

Run [the trainer](../../../../examples/studio/gpu_digits.py) through [Studio](../../../../STUDIO.md#choose-a-batch-for-a-custom-trainer) with seeds 181, 739 and 1181 and both goals. For each frozen directory call `examples.studio.gpu_digits.assess(path, receipt)` with the printed digest. The [earlier CPU calibration](../../studio/BATCHES.md) used the [archived pilot](../../studio/archive/pilot-b51ad52.txt).

## Does remembering recent sessions help?

On the [historical depth panel](../PROTOCOL.md), we kept the same four instruments, nine sessions per instrument, horizon, filters, fee, delays, quote coverage and decision rule. We averaged forecasts from the last one, two and three training sessions in Quality. All eight choices were frozen before grading and each was replayed. Both modes chose **no action on all four instruments**. The common audit covers 116,873 matched opportunities. The alternative flow/tree average triggered only 2 actions in Card and 8 in Quality across the four instruments. No evidence of reliable improvement. These are quote simulations without actual fills or impact.

## Reproduce

Run from the checkout with the system benchmark dependencies installed. Downloads are explicit. Use a fresh directory per run. Keep each digest outside its output directory. Set the three thread limits for the CPU panel.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.system.auto.effort.fetch raw
python -m benchmarks.system.auto.effort.run freeze raw primary --workers 8
python -m benchmarks.system.auto.effort.run assess raw primary --expect PRIMARY_RECEIPT
python -m benchmarks.system.auto.effort.extra freeze raw extra
python -m benchmarks.system.auto.effort.extra assess raw extra --expect EXTRA_RECEIPT
python -m benchmarks.system.auto.books books --download --workers 3
python -m benchmarks.system.auto.panel prepare books quotes
python -m benchmarks.system.auto.effort.depth freeze quotes
python -m benchmarks.system.auto.effort.depth assess quotes --expect DEPTH_RECEIPT
```

The allocation question is related to [Hyperband](https://www.jmlr.org/papers/v18/16-558.html) and [BOHB](https://proceedings.mlr.press/v80/falkner18a.html). These runs use fixed recipes and proposal limits. The ensemble shares the use of out-of-fold predictions with [AutoGluon](https://arxiv.org/abs/2003.06505) and fits a single convex mixture. None of those systems was a competitor in this experiment.
