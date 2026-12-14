# Which fixes survive a new task?

[Home](../../README.md) · [Raw receipts](repair/) · [Paper review](PAPERS.md) · [Market study](CROSSING.md)

A linear classifier predicts **111 of 242** leaf outlines correctly on OSULeaf. The repair fixes 109 mistakes and introduces two, reaching **218 of 242**. On OliveOil it fixes one error but introduces four, falling from 27 to 24 out of 30. A list of winners would hide that second case.

## Results

Classification accuracy averaged over tasks, one vote per task. The first attempt is logistic regression. The repair chooses a recipe on development folds or keeps that first attempt. Outcomes include unchanged models.

| Wave | Tasks | Linear | Adaptive | Wins / ties / losses |
|---|---:|---:|---:|---:|
| Initial waveforms | 40 | 82.82% | 89.30% | 24 / 14 / 2 |
| Initial tables | 24 | 85.46% | 87.77% | 12 / 11 / 1 |
| Further waveforms | 24 | 61.00% | 78.06% | 20 / 4 / 0 |
| Further tables | 12 | 73.78% | 79.79% | 6 / 4 / 2 |
| All | **100** | **77.13%** | **85.09%** | **62 / 33 / 5** |

**A stronger comparison changes the conclusion.** Always using level and difference contrasts on series and ExtraTrees on tables gives **84.95%**. The adaptive rule wins 27, ties 49 and loses 24 against those alternatives. Its mean advantage is 0.14 percentage points and its median is zero. It also uses more fits. At a tight compute budget try the fixed alternatives first.

Five losses against the original are Lightning2, OliveOil, OpenML 16, 38 and 54. See the [64 grades](repair/grades.json) and [36 grades](repair/transfer/grades.json) for each corrected and broken count. The 83,182 evaluation rows are heterogeneous. Pooling them gives much more influence to larger archives.

### What if some test inputs are repeated?

After grading we [checked exact input overlap](repair_overlap.py) using every feature and excluding the target. Missing values match missing values. We found 3,833 test rows in 28 tasks with a vector already present in training. Equal input values can come from independent events or coarse measurement. They are a warning for memorization, not proof of leakage.

The [sensitivity check](repair/overlap.json) kept the same model choices. It refit the affected tasks, required the original full-test counts to match, then scored only the 79,349 rows with unseen vectors. The task averages were **76.98% linear, 84.94% fixed and 84.94% adaptive**. The adaptive advantage fell to **0.006 percentage points** with 25 wins, 49 ties and 26 losses. This post-hoc check does not address near duplicates, shared people or temporal drift. The portable report lets you switch populations.

## Why the second wave matters

1. **First attempt.** Preserve initial out-of-fold probabilities before researching the correction. In the first 40 series tasks 268 of 1,152 errors had model confidence of at least 0.9. Small training sets and fixed coordinate features suggested testing sensitivity to motif location. Confidence alone cannot diagnose its cause. [Initial receipt](repair/first.json) · [commit](https://github.com/moti4k/RigorML/commit/d03b7ab)
2. **Alternative mechanisms.** Measure local contrasts with multiple spacings, maxima, peak positions and the fraction of outputs above thresholds fit within each training fold. Add first differences in a separate candidate. On tables test 160 extremely randomized trees. Include a half mixture with the linear probabilities. [Decision record](repair/choices.json) · [commit before grading](https://github.com/moti4k/RigorML/commit/dee5c8c)
3. **A policy hypothesis.** On the first 40 waveforms the fixed levels-plus-changes model scored 90.18%, above the adaptive 89.30%. On tables adaptation beat the fixed forest. Freeze a specialized rule and its opposite on 36 additional tasks. [Rule](repair/transfer/policy.json) · [commit before grading](https://github.com/moti4k/RigorML/commit/42ed87e)
4. **Failure to transfer.** The specialized rule scored 78.06% against 78.59% for its opposite, with 9 wins, 18 ties and 9 losses. The new waveform comparison reversed direction, 77.19% fixed versus 78.06% adaptive. Keep both options available. A routing rule needs another independent comparison before promotion.

The transform is a compact independent variant inspired by [ROCKET](https://arxiv.org/abs/1910.13051), [MiniRocket](https://arxiv.org/abs/2012.08791) and [MultiRocket](https://arxiv.org/abs/2102.00457). See the [MiniRocket code](https://github.com/angus924/minirocket/blob/main/code/minirocket.py) and [MultiRocket implementation](https://github.com/ChangWeiTan/MultiRocket). We use 16 nine-point contrasts and at most five dilations. Adding changes also increases feature count, so the effect of differencing alone remains open. The table comparison follows questions about irregular inputs and the value of tuning raised by [Grinsztajn et al.](https://arxiv.org/abs/2207.08815) and [McElfresh et al.](https://arxiv.org/abs/2305.02997). The trials here evaluate a different tree estimator.

## Use on an independent-row classification task

```bash
python -m rigorml repair fit.csv new-run --target label --kind series \
  --independent-rows --predict unlabeled.csv
python -m benchmarks.system.repair_report
```

For `series` each row is one **complete, equally spaced waveform** with at least ten numeric measurements in time order. For `table` provide numeric or categorical columns. Drop identifiers. The prediction file must have matching columns in the same order with the target removed. Supply at least two records per class. Outputs are `first.npz`, `decision.json` and optional `probabilities.csv`. The latter is a prediction table without a calibration guarantee. The CLI has no network calls. Use a new directory per attempt.

The objective is ordinary accuracy. A repair must fix at least two mistakes net, win on a strict majority of folds and give up at most one percentage point of macro recall. Among eligible repairs the highest correct count wins, with ties going to the earlier recipe. All transforms refit within each split. The single training example from one rare class in DiatomSizeReduction stays in training on every inner fold and contributes no development score. A large validation gain is still subject to [selection bias](https://www.jmlr.org/papers/v11/cawley10a.html).

**Scope.** The [time series archive](https://www.timeseriesclassification.com/dataset.php) uses its supplied train and test splits. The [OpenML CC18](https://docs.openml.org/benchmark/) subset uses dataset IDs and our own 75/25 stratified row splits with seed 271828. These estimate interpolation. In particular electricity rows are unsuitable for inferring forward forecasting performance. Some tasks contain related recordings, sensors, entities or alternate features of the same observations. Use grouped or chronological evaluations for those deployment questions. No generic agent, trading strategy, competition medal or MLE-bench result is measured by this comparison.

The [report](repair_report.py) groups some related sources into 81 approximate families for sensitivity analysis. A 10,000-draw family bootstrap places the central 95% of the equal-family advantage against fixed recipes between −0.42 and +1.11 percentage points. Grouping is approximate and retrospective. The tasks are convenience samples. Neither a population guarantee nor complete independence follows.

## Reproduce the two waves

Use a fresh private directory and limit BLAS and OpenMP threads. Run the phase commands separately. Record each emitted digest in an independent log before grading. File digests catch drift, but a user with filesystem access can open public labels or replace both files and hashes. The preparation step handles labels for splitting. The first fit and selection steps read only training partitions and input fingerprints.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.system.repair_data work/data
python -m benchmarks.system.repair_first work/data work/first
python -m benchmarks.system.repair_trial work/data work/first work/trial --workers 2
python -m benchmarks.system.repair_trial work/data work/first work/trial --workers 2 --grade-lock "$CHOICES_SHA"
python -m benchmarks.system.repair_transfer work2 fetch
python -m benchmarks.system.repair_transfer work2 first
python -m benchmarks.system.repair_transfer work2 lock --workers 2
python -m benchmarks.system.repair_transfer work2 grade --workers 2 --grade-lock "$POLICY_SHA"
```

To audit exact overlap against the published wave inputs, run `python -m benchmarks.system.repair_overlap work/data work2/data new-overlap.json --workers 2`. This check requires the published input digests.

Set `CHOICES_SHA` and `POLICY_SHA` to the respective digests from your run. The two original runs used Python 3.11.15, NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3 and scikit-learn 1.7.2. Serialized files and floating-point ties can vary across environments. Compare input fingerprints against the first receipts before interpreting changes. Check individual source terms before reuse. Only aggregated results and source metadata are distributed here.
