# Does the ensemble benefit from better features?

[User guide](../../GUIDE.md) · [Prediction rules](DECISION.md) · [C98 results](feature-c98-results.json) · [C99 results](feature-c99-results.json) · [Registration](../../experiments/journal.md)

On Churn the same linear model went from **0.78854 to 0.84810 ROC AUC** with a nonlinear representation. Swapping it into a three-model library moved the final prediction **down from 0.91302 to 0.90474**. A second seed of the original library reached 0.91524. On Monk2 the direction reversed. The linear change lost accuracy, while the full feature policy raised accuracy from 0.90541 to 0.95270. The unit of comparison matters.

## Try a matched feature study

Use one numeric or mixed table, one target and at least two varying numeric inputs. Reserve a fresh directory, a final evaluation population and 24 pipeline fits (six per fold and six refits). Leave `search.max_fits` unset or provide enough for every arm. For a table with genuinely independent rows, a minimal `case.json` is

```json
{"task":{"name":"price","metric":"rmse","split":"iid","target":"price"}}
```

```bash
python -m superml solve .superml-runs/features --csv train.csv --contract case.json --strategy features
python -m superml diagnose .superml-runs/features
python -m superml solve .superml-runs/features --predict future.csv --out forecasts.csv
```

Use [groups or forward splits](DECISION.md#run-on-your-data) if subjects repeat or prediction order matters. Remove identifiers, unavailable columns and target proxies. Declare nominal integer fields as categorical. The strategy is experimental and excludes custom menus, text, multiple targets, calendar and competition-specific transforms. A large number of engineered columns can increase memory and inference cost.

- `result.json` records the chosen library, development fold improvements and vetoes, evaluated rows, predictions' scores and fits. Positive gains always mean better. Look in `solution/receipt.json` for full-development knots and pairs. Keep data-derived receipts local when inputs are private.
- `diagnose` measures each isolated change on matched held rows (`ramps_vs_raw_linear`, `products_vs_raw_linear`, `oblique_vs_raw_hist`). The `original` contrast measures the entire changed prediction against resampling the three unchanged models. `incumbent` and `pooled` answer different selection questions.
- Choose the strategy before opening grades. Once a test has influenced a choice, use new data for confirmation. For inference keep the matching SuperML revision and only open trusted local model files.

## What was implemented

1. **Ramps.** Keep the original inputs. Add clipped linear fractions between adjacent training quantiles at 0, 20, 40, 60, 80 and 100 percent for up to 32 high-cardinality numeric columns. Skip binary inputs and duplicate knots. Impute the median for the added columns. The basis idea comes from [numerical embeddings](https://arxiv.org/abs/2203.05556) and [the authors' implementation](https://github.com/yandex-research/rtdl-num-embeddings). Here a regularized linear model receives the expanded columns directly.
2. **Products.** Try interactions with the same linear estimator. Start with up to 64 varying numeric columns by distinct count and name. If there are over 32 pairs, take the 16 with highest absolute correlation, then prioritize pairs whose most frequent member has been used least often. Fill missing values, standardize and clip at ±5 before multiplication. [OpenFE](https://arxiv.org/abs/2211.12507) and its [code](https://github.com/IIIS-Li-Group/OpenFE) motivate measuring incremental utility. Our bounded unsupervised pair list uses a different search procedure.
3. **Projections.** Try sums and ordered differences of those same standardized variables in histogram boosting. [Sparse projection forests](https://arxiv.org/abs/1506.03410) study sparse splits. Our fixed global columns provide a cheap test of diagonal boundaries.

Each transform fits inside its training fold and again on development data for export. The extra-trees slot stays unchanged. A challenger needs over 0.001 gain in the original metric on pooled out-of-fold predictions and a strict majority of positive folds. Time tasks require the last validation window to improve too. Keep the higher pooled gain per slot, breaking ties in registration order. This margin has different practical meaning across metrics. The resulting three-member library uses the same [128-draw rule](DECISION.md#c96--average-over-uncertain-decisions) as the raw control. Short time series with fewer than eight distinct validation times resample whole validation windows in development. A held panel with one time block still has no uncertainty interval.

## What transferred

Wins / ties / losses use a tolerance of 1e-10. Each table counts once. Brackets give a percentile interval for (wins − losses) / tables across 10,000 paired task resamples, with seeds 98 and 99. These intervals describe the selected tasks. No averaging of unlike metrics.

| Change and control | C98 · 24 UCI tasks | C99 · 16 PMLB tasks |
| --- | --- | --- |
| Ramps vs linear, 4 fits each | 18 / 0 / 6 [0.167, 0.833] | 12 / 0 / 4 [0, 0.875] |
| Products vs linear, 4 fits each | 14 / 0 / 10 [−0.250, 0.583] | 11 / 0 / 5 [−0.125, 0.750] |
| Projections vs histogram, 4 fits each | 9 / 2 / 13 [−0.542, 0.208] | 7 / 0 / 9 [−0.625, 0.375] |
| Feature policy vs raw resampling, 24 vs 12 fits | 8 / 4 / 12 [−0.542, 0.208] | 7 / 2 / 7 [−0.438, 0.438] |
| Feature policy vs two seeds, 24 fits each | — | 8 / 0 / 8 [−0.500, 0.500] |
| Direct ramp substitution vs raw, 12 fits each | — | 5 / 1 / 10 [−0.750, 0.125] |

**C98** reused the first split from the eligible [C95](decision-c95.json) and [C96](decision-c96.json) tables. Those results were known. All 24 earlier transfer or resampled scores reproduced within 1e-10. The full run had 18,359 held rows, 576 pipeline fits and 63.60 summed fit seconds. An initial freeze stopped on short series after 262 fits with no grades. We corrected the time resampling rule and restarted.

**C99** used [16 different public datasets](feature-c99.json) from [PMLB](https://github.com/EpistasisLab/pmlb), eight regression and eight classification. Sample up to 2,500 rows per source with seed 99, drop the phone identifier, and group identical input vectors on the eight tables with repeats. The other eight use IID splits. Use seed 431. Some distributed categorical codes are treated as numbers. The tables include synthetic and ordinal tasks. This is a new panel for these comparisons with one split per table, without a claim of prior model blindness.

For the matched control, average the raw predictions from seeds 431 and 1431 before fitting the decision rule and at inference. Keep the exact same training and prediction rows. The direct substitution swaps only the linear representation before repeating the rule search. For all 16 tables freeze every arm before grading any. There were 5,182 held rows and 576 physical fits (12 shared raw, 12 variants and 12 extra seed per table) taking 83.86 summed fit seconds. Fit times exclude verification, I/O outside attempts and decision search. Equal fit counts do not guarantee equal compute.

The primary C99 contrasts were ramps against raw linear and the entire policy against two seeds. The latter had positive paired evidence on Monk2 and adverse evidence on Churn and Waveform. Other comparisons are secondary. Per-task intervals use 1,000 draws on the independent evaluation units, conditional on fitted predictors, with no multiplicity correction. This experiment assesses numerical methods. No new Codex ballots were collected.

## Reproduce

The original training receipts use [revision 415e7c6](https://github.com/moti4k/superml/tree/415e7c6). For a stored run, use the code revision that created its lock. Later revisions can check the public report and train a fresh run in another directory.

Run `python -m benchmarks.system.feature_report` offline for the aggregate and decision checks. It rechecks the published task list, controls, switches, fit counts, signed gains and archived grades. To refit on macOS with the [pinned packages](../../ml_system/requirements.txt), use separate empty directories. Add `--hide` for any extra copies of the input tables and prior runs. The first step downloads public tables and fits isolated processes. The second opens the locked evaluation data.

```bash
python -m benchmarks.system.feature_study freeze /tmp/features98
python -m benchmarks.system.feature_study grade /tmp/features98
python -m benchmarks.system.feature_confirmation freeze /tmp/features99
python -m benchmarks.system.feature_confirmation grade /tmp/features99
```

The manifest binds the runner and local copies to a run. Timing, environment and local path hashes vary. The published reports contain aggregate statistics and hashes. Raw tables and pickled models remain local.
