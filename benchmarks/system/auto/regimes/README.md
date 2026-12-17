# Identical training fits can disagree on new inputs

[Run the checks](../../../../DISCOVERY.md#check-for-indistinguishable-splits) · [Held scores](results.json) · [Column order study](order.json) · [Replay](#replay)

When several models look equally plausible, first ask which observations could distinguish them. We examined two questions. Does a more detailed error analysis improve the choice of a prediction rule? Can a model be sensitive to an implementation detail despite unchanged training predictions?

## A failure that survived group validation

On the previously studied [Energy Efficiency dataset](https://doi.org/10.24432/C51307) by Tsanas and Xifara, a histogram booster won the grouped development comparison for heating. It scored 5.158 RMSE there and **13.840** on three held building geometries. On one geometry the mean prediction was 35.51 against a measured mean of 11.89.

With the same 576 fit examples, changing the order of the columns consistently in fit and query gave the following first tree splits. Values refer to zero-based indices of original features. Branches are aligned up to swapping left and right.

| First column in cycle | Actual root | Training assignments changed | Held assignments changed | Mean prediction on geometry 5 |
|---|---|---:|---:|---:|
| Compactness | Compactness ≤ 0.735 | 0 | 0 | 35.51 |
| Surface area | Surface area ≤ 686 | 0 | 64 | 36.08 |
| Wall area | Roof area ≤ 183.75 | 0 | 64 | 12.07 |
| Height | Height ≤ 5.25 | 0 | 64 | 12.07 |

All four splits had the same training gain, 51009.2086. The [scikit-learn 1.7.2 split selector](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L609-L622) updates the best feature only on a strict gain increase. Equal partitions can therefore yield different routes for observations in the gap between training values. The maximum training prediction range across all eight rotations was zero. The largest query range was 26.386. The initial result remained unchanged under a median across rotations. Choosing the most favorable rotation after grading would leak the evaluation.

**Action.** Compare fit-equivalent cuts, inspect actual model thresholds, and collect or withhold development examples on which the cuts disagree. Repeat in identical order to distinguish run noise. The first-tree route changed for 64 Energy rows. Scanning every eligible raw midpoint flagged 192. In the first diagnostic implementation a reversed split included equality on the wrong side. We corrected the complement of ≤ to > and repeated the diagnostic. Predictions and recorded model scores did not change. In the first eight tasks it also missed real order sensitivity on Bike and Steel. Local tree nodes, feature bins and ties outside the scan can matter. The [diagnostic](../../../../ml_system/auto/split_twins.py) supports both a feature-only check and a full model stress test. Predictions can be unstable even if the aggregate score changes little.

This is a post-hoc investigation. We already knew both Energy outcomes. We do not count either Energy target toward the eight-task comparison. We evaluated five preliminary rotations for heating before fixing the all-column replay.

## Which prediction rule traveled?

Each row is a separate development case with one held partition. RMSE is in that task's units. Lower is better. All rules share exactly the same model predictions. The single model and all weights were selected before revealing any held scores. The experimental question concerns choosing among these fits. The primary comparison was the spread rule against the global grid.

| Dataset | Single | Equal | Global grid | Random split | Spread | Neighbors | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real estate | 9.5855 | 9.2893 | 8.8917 | 8.9496 | 8.8068 | 9.5510 | 9.0910 |
| Auto MPG | 5.0927 | 4.7692 | 4.8141 | 4.8119 | 4.9516 | 4.9930 | 4.9653 |
| Red wine | 0.6012 | 0.5959 | 0.5960 | 0.5960 | 0.5968 | 0.6096 | 0.5981 |
| Abalone | 1.9538 | 1.9514 | 1.9463 | 1.9463 | 1.9443 | 2.0034 | 1.9572 |
| Power | 3.3227 | 3.6176 | 3.3035 | 3.3035 | 3.3035 | 3.3554 | 3.3050 |
| Appliances | 58.0599 | 57.5912 | 57.5856 | 57.5856 | 57.5731 | 58.7207 | 57.5728 |
| Steel | 9.6958 | 9.4087 | 9.4313 | 9.4313 | 9.4244 | 9.5930 | 9.3785 |
| Daily bikes | 1210.4116 | 1267.4436 | 1207.0081 | 1207.0081 | 1207.9855 | 1208.5721 | 1206.0035 |

The global grid beat the single development winner on 8/8 tasks and equal weights on 5/8. Averaging the eight relative changes against the single winner gave −2.29%. The spread rule beat the grid four times, tied once and lost three times. **Its average relative RMSE increased 0.24%.** Neighbors increased RMSE by 2.72% and combining the two proposals increased it by 0.71% relative to the grid. Retain the global blend as a candidate. The results do not establish a universal winner. The study has one seed, related energy datasets and previously visited sources. It tests a particular error analysis, leaving the value of other EDA open.

### Decisions and sources

- **Single** minimizes pooled development RMSE across Ridge, ExtraTrees, histogram boosting and a two-layer MLP. **Equal** averages all predictions. [Smith and Wallis](https://warwick.ac.uk/fac/soc/economics/staff/academic/wallis/publications/smithwallis_obes_09.pdf) motivated keeping a control free of fitted weights because estimation error can offset a theoretical advantage.
- **Global grid** minimizes squared error over four votes shared between models, with repeated votes allowed. Ties prefer smaller squared weight norms then earlier columns. Compare [Breiman, Stacked Regressions](https://doi.org/10.1023/A:1018046112532) on learning nonnegative coefficients from cross-validated predictions. We add discrete votes and unit total weight. We inspected [scikit-learn's stacking code](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/ensemble/_stacking.py#L244-L268) and built the forward folds explicitly to avoid assigning forecasts to an initial history with no earlier fit.
- **Spread** was specified before this literature pass. For each development row compute max minus min prediction. Fit the same grid separately below or at the median and above it. Shrink each estimate halfway toward the global solution. At prediction time only the current row determines the regime. **Random split** permutes the development regimes and samples independent query assignments with the same expected frequency. This tests whether arbitrary extra flexibility helps.
- **Neighbors** adapts the local error idea from [Moura, Cavalcanti and Oliveira, Table I, m3](https://arxiv.org/pdf/1904.04645). Standardize with development moments and choose the lowest weighted squared error over the 32 nearest OOF rows, with weights proportional to 1/(1+distance). The neighborhood and weighting are study choices. **Combined** averages spread and neighbor predictions. Removing the local rule isolates the cost of this transfer. These choices do not establish novelty or compare full agents.
- An initial 47-second elapsed window included source discovery, reading relevant sections, metadata checks and code inspection. The later split investigation was separate. We did not perform a full systematic review or execute the original paper implementations. Most importantly, each evaluated strategy uses the same fixed input and forecast bank. No paper-specific score was used in selection.

### Early elimination

Within each training fold, grow the ensemble and MLP to steps 4, 16, 48 and 96. Keep Ridge fixed. At each step retrospectively keep the best two by development RMSE, then let the best final development score among those survivors choose the forecast. Compare the chosen forecast with the unrestricted development winner. No repeated decisions on outer scores.

| Step | Final development winner discarded | Held RMSE >1% worse | Worst increase | Cumulative stage CPU s |
|---|---:|---:|---:|---:|
| 4 | 5/8 | 3/8 | 7.07% | 1.07 |
| 16 | 3/8 | 1/8 | 7.85% | 4.11 |
| 48 | 0/8 | 0/8 | 0% | 12.12 |
| 96 | 0/8 | 0/8 | 0% | 24.32 |

At 16 steps the selection sometimes improved the held result despite dropping the eventual development winner. The table reports realized exposure to early elimination. The timings measure growing all three iterative estimators over four inner folds and exclude preprocessing, Ridge and the outer refit. Steps are trees, boosting stages or epochs, with different costs. Eight tasks cannot justify a fixed 48-step rule. Use [the fidelity protocol](../../../../FIDELITY.md) on comparable trajectories.

### Budget and data boundaries

The same one-thread limit, 180 CPU seconds and 300 elapsed seconds per task applied to every rule. We computed the shared bank once and conservatively charged each rule the whole joint process, including the other rules, parsing, refitting, decisions and grading. A one-second reserve covers lock serialization, measured at 0.04 s. All tasks were well below the caps. The entire fit and freeze process including Energy took 38.16 s elapsed, grading took 0.98 s. On the primary eight tasks the spread and global grid shared 0.009 CPU seconds of decision work versus roughly 0.52 seconds for neighbors. Actual inference and implementation costs differ. This is a fixed-budget comparison with shared fits. It does not evaluate how well another system could spend unused time.

The [reader](inputs.py) uses UCI snapshots with [pinned hashes](archives.json). Data and row forecasts stay outside the repository. The following boundaries are constructed studies.

- [Real Estate Valuation, Yeh](https://doi.org/10.24432/C5J30W) groups by 0.01-degree coordinate cells. [Auto MPG, Quinlan](https://doi.org/10.24432/C5859H) omits vehicle names and incomplete rows. It holds out the last three model years with validation by earlier years.
- [Wine Quality, Cortez et al.](https://doi.org/10.24432/C56S3T), [Abalone, Nash et al.](https://doi.org/10.24432/C55C7W) and [Power Plant, Tüfekci and Kaya](https://doi.org/10.24432/C5002N) group identical input rows. We use red wine and the first power sheet. Power measures interpolation in shuffled operating records. Grouped cases use the first of five GroupKFold splits outside and four group folds inside.
- [Appliances, Candanedo](https://doi.org/10.24432/C5VC8G), [Steel, Sathishkumar et al.](https://doi.org/10.24432/C52G8C) and [Bike Sharing, Fanaee-T](https://doi.org/10.24432/C5W894) use sequential one-step prediction with immediate feedback, calendar and lagged outcomes. Earlier observed responses within the held period can be used after their timestamps. Steel writes 00:00 at the end of the prior date. We advance that timestamp one day and assert a continuous clock. The last fifth is held with one gap row. Four expanding development folds also have a one-row gap. These inputs are unsuitable for fixed-origin multi-step forecasts.
- Energy retains the [earlier geometry split](../intake/README.md) with an extra independent estimator at full scale. It is a known failure case. The scoring program and training program can read the original archives. The receipt protects against accidental edits between processes, with no claim of adversarial isolation.

## Replay

From a checkout with the repository dependencies, use a fresh private directory and permitted UCI downloads. The original host used Python 3.12.13, NumPy 2.5.5 and scikit-learn 1.7.2. The order study uses private tree internals for the two Energy root checks only.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
receipt=$(python -m benchmarks.system.auto.regimes.study "$work" "$work/lock.json" --fetch)
python -m benchmarks.system.auto.regimes.study "$work" "$work/lock.json" --expect "$receipt" > "$work/results.json"
python -m benchmarks.system.auto.regimes.order "$work" > "$work/order.json"
```

Compare numeric decisions and scores in [results.json](results.json). Timings and lock digests change on rerun. The two numbers in each timing array are CPU and elapsed seconds. The [order replay](order.py) makes an entirely separate post-hoc comparison.
