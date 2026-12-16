# Do 1,500 candidates justify a new ensemble rule?

[Protocol](PROTOCOL.md) · [Task and split hashes](panel.json) · [Frozen choices](choices.json) · [Held results](grades.json) · [Task effects](summary.json) · [Archive audit](precision.json)

**Keep the existing stacker available.** The experimental pairwise method improved on choosing a single configuration but used far more models. Against the existing log loss stack and a greedy ensemble it offered no clear gain. It stays opt-in.

We used the [TabRepo](https://proceedings.mlr.press/v256/salinas24a.html) November 2023 archive. We intersected [244 task records](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/data/metadata/task_metadata_244.csv) with [OpenML suite 271](https://www.openml.org/api/v1/json/study/271). The panel contains every binary task below 8,000 rows in that intersection, 21 tasks × three folds. All 63 validation and test row orders matched OpenML repeat zero. Each fold supplies 1,520 to 1,530 model configurations. We sealed all weights before requesting test data or published scores.

## Results

Mean ROC AUC, higher is better. Each task contributes once after averaging three folds. Counts show the **new pairwise method** against each row. The last column is its gain over that row.

| Approach | Mean AUC | Mean active weights | Wins / ties / losses | Mean gain |
|---|---:|---:|---:|---:|
| Best validation AUC | 0.917619 | 1 | 17 / 1 / 3 | +0.001961 |
| Top ten equally weighted | 0.917838 | 10 | 14 / 1 / 6 | +0.001742 |
| Equal family winners | 0.916181 | 10.4 | 16 / 0 / 5 | +0.003399 |
| Greedy selection over winners | 0.919856 | 4.8 | 12 / 0 / 9 | −0.000276 |
| RigorML log loss stack over winners | 0.919747 | 7.7 | 9 / 1 / 11 | −0.000167 |
| Equal smoothed families | 0.916751 | 50.7 | 15 / 0 / 6 | +0.002829 |
| Pairwise stack over winners | 0.919224 | 6.9 | 10 / 2 / 9 | +0.000356 |
| Pairwise stack over smoothed families | 0.919580 | 31.3 | — | — |

The primary gain over a single model had a 95% task bootstrap interval of +0.000108 to +0.004053. The two-sided sign test gave p = 0.0180 after Holm correction across seven comparisons. The largest regression was −0.00682 on blood-transfusion-service-center. Excluding eight dataset IDs also present in our LCBench archive left 11 wins, a tie and a loss, mean +0.001463. Against the existing stack, the interval ran from −0.001050 to +0.000838. Tiny positive weights count toward size. Actual latency depends on the fitted models.

## Why test pair differences?

An AUC comparison asks how often a randomly chosen positive outranks a negative. Our [experimental method](../../../../ml_system/auto/ranking.py) minimizes a smooth surrogate. For each family, average the five highest-AUC distinct validation vectors, keeping fewer if needed. Let D be the vector of score differences for a positive and a negative. Fit nonnegative, unit-sum weights w to minimize

```text
E[(1 − wᵀD)²] + ||w||² / min(n_positive, n_negative)
E[DDᵀ] = Cov(positive) + Cov(negative) + E[D] E[D]ᵀ
```

The two empirical covariances use population denominators. No pair matrix is materialized. See [prior work on the square surrogate and its limitations](https://openaccess.thecvf.com/content/ICCV2021/papers/Yuan_Large-Scale_Robust_Deep_AUC_Maximization_A_New_Surrogate_Loss_and_ICCV_2021_paper.pdf). This implementation uses linear mixtures and a simplex optimality check. Its scores may be poorly calibrated. For a probability product compare log loss, calibration and decision costs separately.

## Check the archive

We matched all 96,213 model-fold records by task ID, fold, family configuration and metric, then recomputed both AUCs from raw float32 arrays. At tolerance 0.000001, **two held scores** differed, both on madeline. Their differences are within the mathematical bound for changing the ordering of ties. That does not identify a cause. On validation, 4,196 discrepancies occurred on Satellite and 15 on philippine. For 2,544 of these, breaking ties alone cannot explain the difference. One single-model choice changed on Satellite fold 2. Selecting by our raw predictions gave held AUC 0.997444 versus 0.994604 for the published validation choice. We kept the registered raw-input calculation for every method. See the [precision audit](precision.py).

## Reproduce

Use the [original context](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tabrepo/contexts/context_2023_11_14.py) only where you have permission to process its data. All OpenML records had a public license field at inspection. Check source terms. This repository includes scores, names and hashes only. Allow about 1.3 GB for downloads plus temporary space. Use a fresh private directory. The scripts need curl, NumPy, SciPy, scikit-learn, threadpoolctl and PyArrow. We used Python 3.14.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.8.0, threadpoolctl 3.6.0 and PyArrow 22.0.0 on Linux.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=$(mktemp -d)
m=benchmarks.system.auto.tabular_replay
python -m "$m.fetch" val "$r"
python -m "$m.run" freeze "$r"
# Record the last line outside the working directory as CHOICES.
python -m "$m.fetch" test "$r" --expect "$CHOICES"
python -m "$m.run" grade "$r" --expect "$CHOICES"
# Record the last line as GRADES.
python -m "$m.audit" "$r" --choices "$CHOICES" --grades "$GRADES"
python -m "$m.precision" "$r" --choices "$CHOICES" --grades "$GRADES"
```

Use the receipts from your run. They include CPU timings. Validation downloads took about 690 s including retries and parallel prefetch of the slower files on another host. Test data and the score table took 127 s. Choosing all rules together used 40.81 CPU seconds. Grading used 1.26 CPU seconds. Checking the published table took 15.2 s, and the precision audit took another 15.9 s. The archived training cost is outside this calculation. No new training, independent agent sessions or official AMLB positions are implied. For a separate run with real training, see [the multiclass comparison](../amlb_local/README.md).
