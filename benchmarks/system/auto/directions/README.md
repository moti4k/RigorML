# Does an error pattern suggest a new feature?

A linear predictor may miss an effect shared across several coordinates. Suppose the signal depends on the square of a rotated direction. Under symmetry, the linear correlations can vanish. If the linear model tends to underpredict on both ends of that direction, its residual still contains information about the missing term.

For standardized fit inputs X and each centered residual r, let W be the inverse square root of the empirical covariance plus 0.1 I and Z = X W. Find eigenvectors of Zᵀ diag(r) Z / n with the largest absolute eigenvalues. The Rayleigh quotient measures how much the residual varies with squared projected distance. Append (Z v)² to the original inputs, standardize on fit and refit the linear model. A second version bounds the influence of large residuals with tanh. For classification use one-hot residuals against fitted probabilities, dropping the redundant last column. Directions and their coefficients change with the task.

[Li's principal Hessian directions](https://escholarship.org/content/qt38m3m5pq/qt38m3m5pq.pdf) motivated the test. On non-Gaussian inputs we treat the moment as a proposal. Heavy tails, collinearity, overfitting the residuals and cancellation across subgroups can all mislead it. In particular a symmetric odd response can have zero second moment. Dense eigendecomposition has cubic feature cost. For wide sparse or time-dependent data use a task-specific implementation.

## What survived the control?

[Initial protocol](PROTOCOL.md) · [Initial results](results.json) · [Second protocol](REPLICATION.md) · [Matched results](paired.json)

All numbers are changes in held loss relative to the indicated control. Positive means lower error. Each task contributes the mean over three splits, regardless of record count. We selected on check rows, sealed predictions for every split, then graded. We used one numeric thread. Model and selection time including saving arrays was 3.56 s and 1.93 s in the recorded runs. Downloads, loading, audit and review are additional. These measurements describe the local benchmark.

| Comparison | Tasks | Improved / tied / worse | Mean reduction | Task bootstrap 95% |
| --- | ---: | --- | ---: | ---: |
| Add fitted directions and two blends to six options | 16 | 9 / 7 / 0 | 2.54% | 0.59 to 5.23% |
| Same contrast on additional tasks | 12 | 1 / 7 / 4 | 1.37% | −0.38 to 4.53% |
| Fitted versus random directions with equal blend slots | 12 | 2 / 6 / 4 | 1.14% | −0.98 to 4.53% |
| Fitted versus random directions without blends | 12 | 2 / 9 / 1 | 1.21% | −0.95 to 4.56% |

On the first panel, 14 of 17 changes selected a blend. On the second panel the matched improvement was concentrated in xd6 (22.45%, 2.94% and 29.15%). One lawsuit split regressed by 11.57% when the random alternative was unavailable. The latter is a cost of removing an option, even though no learned direction won that split. Retain the incumbent and compare against random axes with equal opportunities to blend. The new proposal stays optional.

## Try it on your numeric table

Use an [Auto exchange](../../../../OPEN.md) with an iid split and a numeric response or numeric class labels. Supply a fresh destination and the receipt printed by export. The generator sees training labels and anonymous query inputs. Reserve at least two trials for the following comparison.

```bash
python -m rigorml auto open export exchange table.csv card.json
python -m rigorml auto directions exchange forecasts --expect EXPORT_RECEIPT
source_file=ml_system/auto/directions.py
entries=(--entry ref "$source_file" forecasts/linear.csv --entry learned "$source_file" forecasts/residual.csv)
python -m rigorml auto open freeze study table.csv card.json --external-only --control ref "${entries[@]}"
python -m rigorml auto open audit study table.csv --expect STUDY_RECEIPT "${entries[@]}"
```

The example shows one isolated contrast. For stronger checks, pass trees, radial, squares, random, pca and bounded as additional entries before freezing. Use distinct names such as native_trees. Each CSV contains token-aligned predictions. The private directions.json includes training means, scales, fitted axes, column order and file hashes. Verify the exchange and training process independently for untrusted entries. The grader checks identities and metrics, and cannot prove an outside generator followed the split.

## Reproduce the two panels

[Source revision and data descriptions](https://github.com/EpistasisLab/pmlb/tree/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68/datasets) · [First inputs](../pmlb.json) · [Second inputs](inputs.json). Check individual terms. Use the system requirements. No raw tables are included. Run each audit with the digest printed by its freeze.

```bash
python -m benchmarks.system.auto.directions.study first-data first-run --fetch
python -m benchmarks.system.auto.directions.study first-data first-run --audit FIRST
python -m benchmarks.system.auto.directions.fetch more-data
python -m benchmarks.system.auto.directions.replicate more-data more-run
python -m benchmarks.system.auto.directions.replicate more-data more-run --audit SECOND
```

Audit results include all trial scores, including losers. The second study reports unadjusted exploratory comparisons alongside the prespecified matched test. Times and resulting receipts vary on repeat. A second local run reproduced all 84 selections and scores. The PMLB tables are development data. Distinct filenames do not guarantee independent populations.
