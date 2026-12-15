# Can RigorML improve its own choice of experiments?

[Set a deadline](../../../../ALLOCATION.md) · [First protocol](PROTOCOL.md) · [Second protocol](followup/PROTOCOL.md) · [CPU search depth](../effort/README.md)

**Decision · keep historical scheduling optional.** Across both panels, ranking by similar prior successes bought the same average improvement as cheapest first. Reserving one attempt per family in the second study lost useful repeats. A user can still reserve an essential pilot. The allocation study gives no evidence that enforcing universal coverage is optimal.

## Results

Start with Card 8 on every split. Select which splits get a full Quality 11 repeat, paying for the new fit. Positive numbers are the mean percentage reduction of held-out loss relative to Card. Average two seeds within each table first. Log loss and RMSE are compared through relative changes. The numeric values are specific to these tasks. The last row is a higher-cost reference.

| Rule | First 14 tasks | Extra CPU | Other 14 tasks | Extra CPU |
|---|---:|---:|---:|---:|
| Fixed order | 2.19% | 41.370 s | 0.82% | 47.285 s |
| Lowest CPU cost first | 1.71% | 36.065 s | 7.37% | 44.582 s |
| Historical odds | 1.71% | 41.133 s | 7.37% | 44.582 s |
| One per family first | — | — | 5.54% | 47.198 s |
| Every repeat | 2.84% | 84.166 s | 7.37% | 95.502 s |

Each rule had the same cap within a panel. Time quotes came from the completed runs, so duration prediction is outside this test. The additional CPU caps were 42.083 and 47.751 seconds. Initial Card fits and all repeats together used 255.07 process CPU seconds. Both panels used single-threaded fits distributed across up to six worker processes. This tests where to deepen a portfolio of tasks, with limited evidence for choosing among mechanisms inside any one task.

1. **Probability alone omitted large gains.** The first policy missed both costly `phoneme` repeats. Relative differences to fixed order averaged −0.47 percentage points, paired bootstrap 95% interval [−1.42, 0]. The [first audit](audit.json) covers all 28 splits. The estimated probability of clearing the development threshold had Brier loss 0.1102 versus 0.1023 for a constant 0.1 on 26 gradable splits.
2. **The repair introduced a different cost.** The second policy tried coverage before repeats on [14 other tables](followup/panel.json). It purchased 15 runs versus 26 for cheapest first. The [difference](followup/audit.json) was −1.83 points [−3.60, −0.35]. Development Brier loss was 0.1016 versus 0.0957 for the constant. Neither policy passed the preregistered rule. A clear development gain and better audit performance are different events.

## Reproduce the decision

```bash
python -m benchmarks.system.auto.allocation.review
python -m benchmarks.system.auto.allocation.retrieval
```

The offline review checks decision ancestry, task separation by dataset ID, CPU prices, choices, paired intervals and the promotion rule. The 39 development tables include repeated seeds and related problems. Excluding literal task IDs cannot exclude every statistical relationship. Old papers and dataset variants may be familiar. These are development studies, with no competition rank or profit claim.

The [extractor](history.py) reads only development comparisons from the original private run archive. It verifies source decisions against the published locks before writing the compact table. Without that archive the public review checks the extracted table's digest and referenced receipts. It cannot authenticate the original fits. Of 606 comparisons, 530 are ordinary proposals and 76 are the inner ensemble against its incumbent. The latter have 7 clear wins, 57 inconclusive results and 12 clear losses. The measurements never include audit labels.

For a new training replay, use one machine and the same environment for freeze and grade. CPU timings, hashes and choices may change. The original snapshots are [round one](https://github.com/moti4k/RigorML/commit/bcce64a9d05b0573e8239cd14d950a8715c5038b) and [round two](https://github.com/moti4k/RigorML/commit/9f2f1b8f20bd019514fcc721482c79bffdcf3b2d). Archive both printed receipts outside the run.

```bash
d=$(mktemp -d)
p=benchmarks.system.auto.allocation
python -m "$p.freeze" "$d/data" "$d/run" --download --jobs 2
python -m "$p.choose" "$d/run" --expect FREEZE_RECEIPT
python -m "$p.grade" "$d/data" "$d/run" --expect CHOICE_RECEIPT
```

To repeat the second study add `--followup` to freeze and choose. The grader uses the sealed panel identity. Data sources and hashes are in the two panel files. Confirm local access terms before downloading.

## Next policy challenge

Forecast the *size* of improvement as well as the chance of success. Use a cheap fit-only diagnostic such as disagreement of the current leaders on the expensive subset. Estimate runtime from a pilot, charge its cost, allow missed deadlines to count against the policy, and compare with cheapest-first and a fixed recipe on a new panel. Freeze the routing rule and forecast before opening the next check. Keep improvements to the learner, scheduler and execution overhead as three separate measurements.
