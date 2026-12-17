# When a validation winner changes

[Use the commands](../../../../DISCOVERY.md#check-what-changes-the-winner) · [Request errors](results.json) · [Held group errors](stress.json) · [Negative controls](null.json)

## Can a short request determine the experiment?

An independent agent wrote and labeled 50 English and 50 Russian fictional requests without reading the implementation. We preserved the [first rules](initial.py) before inspecting the [requests](requests.json). The development rules reuse all 100 examples. General and unknown count as correct when they match the reference. The previous row describes default CLI fields when the user gave no options. This is a field extraction study. It does not measure a human's first run or compare agent quality.

| Exact matches out of 100 | Domain | Purpose | Data | All three | Missing called ready out of 25 |
|---|---:|---:|---:|---:|---:|
| Previous defaults | 17 | 28 | 26 | 2 | 25 |
| Frozen first rules | 77 | 73 | 61 | 31 | 5 |
| Revised on these examples | 79 | 76 | 84 | 47 | 0 |

First joint matches were 16/50 RU and 15/50 EN. Revised results were 21/50 and 26/50. A simple statement like “есть 100 мс” supplies a budget clue and says nothing about training data. The revised rules returned unknown data status 39 times. One unknown reference was still called ready. The report lists fallback counts by field, confusion tables and every incorrect guess by one-based request number. Use the actual project and explicit user corrections before acting. Re-evaluate future changes on new inputs.

## Does better local RMSE identify the best model on new groups?

The first 3 columns in the middle show selections based on development rows. The last two columns use a separate scoring process. All matches below use RMSE in each target's native units. Both Energy targets share buildings. Keep them together when counting independent tasks.

| Target | Random rows | Held groups | Minimax | Outer winner | Outer RMSE of group choice → best |
|---|---|---|---|---|---:|
| Airfoil | within | trees | trees | trees | 3.158 → 3.158 |
| Heating | within | trees | within | surfaces | 2.190 → 1.635 |
| Cooling | within | trees | within | surfaces | 3.221 → 2.860 |
| Yacht | within | within | within | within | 0.692 → 0.692 |

On Airfoil the random choice cost 0.425 RMSE. On Energy the grouped choice cost 0.554 and 0.361. Both schemes missed the same alternative. Only three geometries were held out for Energy. The outer winner is a hindsight comparator. The data are public, prior experiments used Energy and the archive reader can access the labels. Separate processes and receipts protect against accidental changes. These are exploratory development observations.

### Designs frozen before scoring

- Fixed controls are Ridge with alpha 1 on fit-standardized features and ExtraTrees with 100 trees, seed 75. [Within](../../../../ml_system/auto/support.py) estimates a slope on deviations from fit group means. With standardized inputs Z and within-group centering operator C, solve `min_b ||C(y − Zb)||² + ||b||²`. Train the same trees on `y − Zb`, predict the tree residual plus `Zb`. Removing the slope returns the control. This predicts new groups without their means. Compare against [regression-enhanced random forests, step 2](https://haozhestat.github.io/files/manuscript_HAOZHE_ZHANG.pdf). That work uses a Lasso trend. Our hypothesis concerns a shared within-group slope.
- An independent agent wrote [surfaces](../../../../examples/research/group_surfaces.py) before seeing dataset names, samples or the catalog. It constructs linear, quadratic and piecewise features with and without group adjustments, holds out adjacent groups along a high-variation axis and fits convex weights. This is related to [stacked generalization](https://sfi-edu.s3.amazonaws.com/sfi-edu/production/uploads/sfi-com/dev/uploads/filer/1f/ab/1fab5031-da85-4398-ac33-d89e1143922f/93-02-009.pdf). The pilot compares recipes. It doesn't establish novelty or isolate which component helped. Dense designs are intended for small panels.
- Sort unique group keys, reserve indices 1, 5, 9 and so on from zero. Fit four shuffled row folds with seed 75 and four group folds without shuffling on the remainder. Score pooled predictions. For a stress slice retain distances at or above each group fold's 75th percentile of standardized nearest-fit distance. See [Roberts et al. on dependence](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file) and [Meyer and Pebesma on dissimilarity](https://arxiv.org/abs/2005.07939). Our slice is an exploratory stress test with no calibrated coverage.
- Minimax minimizes the worst excess RMSE divided by max(best RMSE, 1e-12) across random, grouped and distant grouped rows. Break exact ties by name. Also show a conservative choice retaining trees unless the 97.5th percentile of the paired difference is negative. Bootstrap complete groups 1,000 times with seed 75 on fixed forecasts. Split credit across exact ties. Strict switch counts only draws where the observed leader leaves first place. Selection, dependent fits and few groups limit inference. Grouped strict switches ranged from 0.1% to 34.3%. Neither selection policy is a default for other problems.
- With a shared positive slope and a new point beyond the training range, absolute error fell from 1 to 0.059 in a numerical example. Reversing the unseen slope raised the corrected error to 3.941 versus 3 for trees. Test stability across groups before extrapolating. Investigate geometry support and the value of the independent basis functions on fresh groups next.

### What can a wider search get wrong?

In [400 paired simulations](controls.py) each fit saw 256 independent Gaussian rows with 16 columns. Another 256 rows measured the change in Ridge RMSE. Search all 120 centered products, score by absolute correlation and preserve the largest score in each of 199 label permutations. Include the observed panel when computing the tail probability. This applies the [maximum statistic principle](https://orbi.uliege.be/bitstream/2268/210172/1/Winkler%20et%20al.%20-%202014%20-%20Permutation%20inference%20for%20the%20general%20linear%20model.pdf) under a global exchangeability assumption.

At 0.05 the unadjusted selected pair flagged 200/200 noise panels. Repeating the entire search per permutation flagged 7/200. Mean held RMSE change after adding a flagged product was +0.00064 across all noise panels, counting zero for abstentions. With signal `0.6 x₀ x₁` plus unit Gaussian noise the corrected scan found the right product in 200/200 panels. Mean change was −0.172. These are strong synthetic positives. A main effect alone can induce a product association. Assess incremental value separately and never shuffle repeated people or time rows as independent.

## Reproduce

Use the repository environment and a fresh private directory. The Linux run used NumPy 2.5.5 and scikit-learn 1.7.2. The [study](study.py) checks archive digests. Source data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) from UCI. We used the first five features to group [Yacht by Gerritsma, Onnink and Versluis](https://doi.org/10.24432/C5XG7R) and [Energy by Tsanas and Xifara](https://doi.org/10.24432/C51307), and angle and chord for [Airfoil by Brooks, Pope and Marcolini](https://doi.org/10.24432/C5VW2C). Group keys approximate the intended novelty. Review them for each application.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
base=https://archive.ics.uci.edu/static/public
curl -fsSL "$base/243/yacht+hydrodynamics.zip" -o "$work/yacht.zip"
curl -fsSL "$base/291/airfoil+self+noise.zip" -o "$work/air.zip"
curl -fsSL "$base/242/energy+efficiency.zip" -o "$work/energy.zip"
python -m benchmarks.system.auto.intake.evaluate > "$work/requests.json"
python -m benchmarks.system.auto.intake.controls > "$work/controls.json"
receipt=$(python -m benchmarks.system.auto.intake.study "$work" "$work/lock.json")
python -m benchmarks.system.auto.intake.study "$work" "$work/lock.json" --expect "$receipt" > "$work/scores.json"
```

Compare numerical results allowing for floating-point variation. A new run has new timings and a different receipt. The original single-thread processes took about 4.24 s to freeze four targets and 1.28 s for synthetic controls on one Linux host. The receipts bind the three study modules, choices, predictions and measured times. Package versions and input digests are recorded separately from deployment assumptions.

## Is a candidate wrong or just too strong?

For squared error let `r = y − control` and `d = candidate − control`. The reduction from taking a step of size `a` is `2a mean(rd) − a² mean(d²)`. Negative alignment means that no positive step can help on these rows. Positive alignment with a losing full step suggests overshoot. For nonzero energy, clipping `mean(rd) / mean(d²)` to [0,1] minimizes the loss along this segment. Retain the control at zero energy. Estimate the step strictly inside each fit using aligned development forecasts. Freeze it before confirmation.

```python
from ml_system.auto.squared_gain import diagnose

# Supply aligned inner out-of-fold vectors on the original loss scale.
review = diagnose(y_dev, base_oof, candidate_oof)
a = review["development_factor"]
frozen_predictions = base_query + a * (candidate_query - base_query)
```

The [symbolic expansion and 4,225 exact rational checks](correction.py) recover coefficients (0, 2, −1). [Lean](../../../../examples/research/Correction.lean) checks integer arithmetic with a common scale. If the alignment and energy estimates each have error bounded by t, a measured margin above 3t suffices for positive gain. The proof does not supply t, certify floating point or predict generalization. [Post-hoc diagnostics](explanation.json) showed negative alignment for both alternatives on Airfoil. On Yacht the independent alternative had positive doubled alignment of 0.595 against energy 5.392. These explanations use revealed outcomes. All four original choices remain unchanged.

### A subsequent test on concrete strength

We registered a [nested comparison](transfer.py) after seeing the four earlier outcomes and before opening the new target. [I. Yeh's UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) contains 1,030 rows. We defined 428 mixtures by all seven component amounts, excluding age. Five outer group folds each contained a four-fold grouped development comparison on the remaining mixtures. All three selection strategies use the same tree and within-group predictions. The hard switch takes the corrected model only when its inner squared error is lower. The partial step uses the factor above. The original freeze took 4.44 s on Linux.

| Strategy | [Pooled outer RMSE](transfer.json) | Mixtures beating trees |
|---|---:|---:|
| Trees | 5.4825 | Reference |
| Full correction | 5.5129 | 215 |
| Hard switch | 5.5144 | 86 |
| Partial correction | 5.4769 | 242 |
| Ridge | 10.4511 | 54 |

The partial step won against trees in three of five folds. A [descriptive paired bootstrap](uncertainty.json) of the fixed predictions used 5,000 draws over full mixtures. The middle 95% of RMSE differences against trees was [−0.0520, +0.0454]. The difference against the hard switch ranged from −0.0714 to −0.0076. This analysis was added after scoring. It omits refit uncertainty and shares training observations between folds. Keep trees as the control. The small gain on one dataset does not justify automatic switching.

For the transfer module use xlrd 2.0.2 in the study environment. Lean 4.19.0 with Std is optional for checking the proof. Continue in the same shell as the first reproduction.

```bash
python -m benchmarks.system.auto.intake.correction "$work" "$work/lock.json" --expect "$receipt"
lean examples/research/Correction.lean
curl -fsSL "$base/165/concrete+compressive+strength.zip" -o "$work/concrete.zip"
stamp=$(python -m benchmarks.system.auto.intake.transfer "$work/concrete.zip" "$work/transfer.lock")
python -m benchmarks.system.auto.intake.transfer "$work/concrete.zip" "$work/transfer.lock" --expect "$stamp"
python -m benchmarks.system.auto.intake.uncertainty "$work/concrete.zip" "$work/transfer.lock" --expect "$stamp"
```
