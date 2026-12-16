# What to do when more trials stop helping

The most useful decision in this example was to change the estimator and how its confidence was learned. The incumbent remained available through the whole search. [Measurements and paired intervals](results.json) · [Run a held comparison](../../../../UNATTENDED.md#long-studies)

## First comparison

[Plan](PROTOCOL.md) · [Runner](run.py). Four familiar tasks bundled with scikit-learn, seed 531. Each arm saw the same examples. Both arms froze before grading. Lower is better.

| Task | Metric | Quality up to 12 | Quality up to 20 | Extra distinct inner predictions |
| --- | --- | ---: | ---: | ---: |
| Wine | Log loss | 0.053288 | 0.053288 | 8 |
| Breast cancer | Log loss | 0.110811 | 0.110811 | 8 |
| Diabetes | RMSE | 50.514627 | 50.514627 | 8 |
| Digits | Log loss | 0.059123 | 0.059123 | 8 |

**Four ties.** Total elapsed time to freeze rose from 12.9 to 17.5 seconds in this run. Three new mixtures lost on development. The diabetes mixture gained 0.24% there with inconsistent halves, and the original choice survived. These extra mechanisms remain optional. Budget alone is weak evidence for any particular search direction.

## Follow-up on handwritten digits

A [stroke-energy classifier](stroke.py) lost on development at seed 532. The incumbent was retained. Held log loss was 0.112867 for the incumbent and 0.132902 for the rejected proposal. We then registered a different comparison on this familiar dataset. [Plan](TRANSFER.md) · [Model](shift.py) · [Replay](replay.py).

We solved a regularized kernel system for class scores. A single temperature learned from predictions on held-out training folds turned the scores into probabilities. A second version averaged similarity across small translations. The original task grader compared the two forecasts to the actual incumbent, with the held rows closed until all three choices were pinned.

| Split | Incumbent | Pixel kernel | Shift kernel | Choice from development | Held log loss |
| --- | ---: | ---: | ---: | --- | ---: |
| 533 | 0.120779 | 0.035803 | 0.035914 | Pixel | 0.035803 |
| 534 | 0.107431 | 0.041254 | 0.035787 | Shift | 0.035787 |
| 535 | 0.087465 | 0.018430 | 0.019056 | Shift | 0.019056 |
| Mean | 0.105225 | 0.031829 | 0.030252 | | 0.030215 |

The simpler kernel accounts for most of the improvement. Translations beat it on one split out of three. On split 535 development selected the weaker kernel. We did not isolate the effect of calibration. These splits overlap and count as **one exploratory task**. This measures a custom method proposed during a Codex session. The unattended CPU runner alone does not invent it. No head-to-head agent ranking follows.

For another small image problem, check whether similar inputs have similar labels within fit folds. If so, try a smooth kernel and estimate uncertainty out of fold. Compare any proposed symmetry against the unmodified kernel. Reject shifts when position carries class information. Price the quadratic Gram matrix and cubic factorization before scaling.

## Reproduce

From the checkout in the research environment, use new private directories. For the historical baseline run the same run.py with ml_system from commit c350a6b. Keep that checkout first on PYTHONPATH for both baseline commands. Running both arms on the current checkout tests today's implementation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
task=benchmarks.system.auto.long_search
python -m "$task.run" "$work/old" 12
python -m "$task.run" "$work/new" 20
# Keep the two printed receipts separately before either audit.
python -m "$task.run" "$work/old" 12 --audit "$old_receipt"
python -m "$task.run" "$work/new" 20 --audit "$new_receipt"
python -m "$task.replay" "$work/shift"
```

The [summary builder](summarize.py) also expects the preliminary seed 532 study under test1/week. Use the same digits task card with 21 total proposals, seed 532, 604800 seconds, a one-week wall, a twelve-hour audit reserve, and one native slot protected for two days. Run stroke.py on the exchange and finish with the entry named stroke. These are brief clock tests. Actual sustained operation over a week remains untested.
