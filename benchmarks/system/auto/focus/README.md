# Does a stacker need only the difficult rows?

**Keep the full fit as the control.** The [tenth-place account from a fraud competition](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763673) reports better results after fitting a second-level logistic model on a high-risk subset. We isolated one part of that recipe on four public datasets. In three cases a 40% subset kept over 96% of the positive examples. The full fit still had slightly higher mean ROC AUC in all four cases.

[Protocol](PROTOCOL.md) · [Task IDs, attribution and hashes](sources.json) · [All fold scores](results.json) · [Diagnosis design](DIAGNOSIS.md) · [Replay](diagnosis.json)

## Rankings

Each model scores every outer test row. We fit four predictors, build their out-of-fold predictions on the outer training portion, convert scores to log odds of empirical ranks and fit the stack. The focused branch uses the upper 40% of the average logit rank, with ties at the cutoff excluded. It omits the original team's domain-specific filter and uses a much smaller bank. The random branch uses equally many rows. Positive means the less frequent class in the outer fit.

| UCI task | Rows | Positives retained | Full AUC | Focused AUC | Random AUC | Unweighted rank average, logit scale |
|---|---:|---:|---:|---:|---:|---:|
| [Climate simulation crashes](https://doi.org/10.24432/C5HG71) | 540 | 97.34% | .956092 | .956046 | .955888 | .955117 |
| [Wilt](https://doi.org/10.24432/C5KS4M) | 4,839 | 99.60% | .992088 | .992075 | .992038 | .992012 |
| [Ozone](https://doi.org/10.24432/C5NG6W) | 2,534 | 96.01% | .927033 | .926639 | .926809 | .927310 |
| [Cylinder bands](https://doi.org/10.24432/C50C7B) | 540 | 72.61% | .901756 | .901405 | .901051 | .900982 |

The comparison unit is the dataset. Numbers average the ten within-fold scores for each seed, then the two seeds. No dataset beat both fitted controls in both seeds. The largest mean AUC loss versus full fitting was 0.000394. These small differences do not establish that the full stack is universally better. The four tasks did not justify the planned scale-up. No fit fell back.

## What went wrong with probabilities?

On Cylinder Bands the focused stack predicted a mean positive probability of **63.55%** while the mean test frequency was **42.22%**. The first number is an average across held folds. We diagnosed the discrepancy using a single intercept fitted only on each outer training set. Choose an offset so that average fitted probability on the full OOF population equals its observed frequency. This corrects one moment. It cannot repair the coefficients. [Reusable helper](../../../../ml_system/auto/prevalence.py)

| Task | Full log loss | Focused log loss | Focused after offset |
|---|---:|---:|---:|
| Climate | .153638 | .177756 | .172456 |
| Wilt | .050208 | .051377 | .051308 |
| Ozone | .145779 | .151818 | .150472 |
| Cylinder bands | .414019 | .613640 | .506738 |

Log loss improved on all four with the adjustment. None matched training on the full sample. ROC AUC was unchanged in all 80 panels. This follow-up used the same tasks after viewing the first scores. It is a diagnosis, with no independent confirmation. An offset fitted on the test labels would invalidate it.

## Reproduce

Use the [OpenML task files](sources.json) under their cited [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) sources. Save each parquet and split file in one directory under its task number with extensions `.pq` and `.arff`. All eight downloads have SHA-256 checks. No credentials or raw observations are bundled.

```bash
python -m benchmarks.system.auto.focus.study /path/to/files first.json
python -m benchmarks.system.auto.focus.diagnose /path/to/files second.json
python -m unittest benchmarks.system.tests.test_focus_transfer
```

The first run trained 1,280 base estimators and 240 stacks using 81.57 CPU seconds. A second fit required 78.12 CPU seconds. It verified all 320 prediction hashes including the score-only reference against the published primary run. Wall times were 85.50 and 79.59 seconds. Exact binary checks are environment-sensitive. See the [package versions](results.json). These are local results using OpenML folds, with no official placement. Random folds do not measure future ozone prediction, transfer to new printers or geographic shifts.
