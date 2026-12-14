# Can we improve probabilities without changing decisions?

[Run guide](../../GUIDE.md) · [Prediction rules](DECISION.md) · [Stacking](STACKING.md) · [Registration](../../experiments/journal.md) · [Test scores](calibration-results.json) · [Confidence records](confidence-c104.json)

On **AG News** the calibrated probabilities improved log loss from **0.48063 to 0.42084** at unchanged 86.82% accuracy. Among predictions with at least 90% confidence, the error rate rose from **60/1,876 (3.2%) to 239/4,997 (4.8%)**. Many more examples crossed that confidence threshold. A workflow that automatically accepts high-confidence predictions needs its own coverage and error checks.

## Run on your data

Use a fresh evaluation set. Choose this strategy when the objective is `log_loss`. It supports binary and multiclass tables and one-column text classification. A three-fold run costs twelve base pipeline fits and a scalar search on development predictions. Use an appropriate group or time boundary. For example, if the deployment population is new authors, create `case.json` with

```json
{"task":{"name":"intent","target":"category","text":"message","metric":"log_loss","split":"group","group":"author"}}
```

```bash
python -m rigorml solve .rigorml-runs/intent --contract case.json --csv labeled.csv --strategy calibrated
python -m rigorml diagnose .rigorml-runs/intent
python -m rigorml solve .rigorml-runs/intent --predict new.csv --out forecasts.csv
```

- In `result.json` compare `selected` and `unscaled` to isolate scaling at identical model weights. Compare against `original` for the separate question of beating the resampled rule. The temperature, vote counts and OOF losses are recorded under `calibration` and `stack`. An absent temperature means identity.
- For any classification run, the CLI's `confidence` report compares top class before a separate threshold, even if the operating metric is F1. The reference is `unscaled` when available, then `original`, then `incumbent`. Check `changed_top_class`, log loss, accuracy, confidence minus accuracy, multiclass Brier score summed over classes, ten fixed confidence bins and error counts at confidence ≥0.90. A bin covers its left edge and excludes its right edge except for 1.0 in the final bin. ECE10 is the population-weighted absolute gap between bin accuracy and mean confidence. Binning can hide within-bin structure.
- The paired loss breakdown fixes the rows on which the reference was correct or wrong. Within a stratum, sum reference loss minus new loss, then divide by the **total** row count. The two contributions add to the overall improvement. The conditional mean divides by that stratum's count and is null for an empty stratum. A held report is diagnostic. Selecting another temperature after reading it requires fresh confirmation.

## Why this test

The [earlier greedy study](STACKING.md) assigned every vote to one member on all nine historical text panels. It also omitted a temperature grid available to the comparator. [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) studied scalar temperature scaling. [Rahaman and Thiery](https://arxiv.org/abs/2007.08792) investigated the order of calibration and averaging for deep ensembles. These papers motivated a test with our own linear and tree predictors.

Hold the greedy votes fixed. Apply `p'ᵢ = pᵢ^(1/T) / Σⱼ pⱼ^(1/T)` to the combined probabilities. [SuperML](../../ml_system/library.py) minimizes pooled out-of-fold log loss over inverse temperatures in [0.25, 4], falling back to identity unless the improvement exceeds 1e-12. The training score reuses the OOF labels that selected the votes. Only an untouched test can assess this entire procedure. A positive temperature preserves the top class, including the tie rule. It can change decisions at a separate probability threshold.

## C103 · New text tasks

All figures are local evaluations on public test splits. Our common metric is log loss (lower is better). These are not official leaderboard submissions. The last column is a 95% paired interval for **unscaled minus calibrated** log loss. Resample normalized duplicate groups 1,000 times with seed 103. Intervals are conditional on training, pointwise and unadjusted for testing multiple tasks.

| Task | Fit rows | Test rows | Accuracy | T | Unscaled | Calibrated | Resampled | Paired gain interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Banking77 subset | 1,217 | 480 | 98.33% | 0.347 | 0.21460 | 0.05411 | 0.10150 | +0.13194 to +0.18449 |
| AG News | 2,250 | 7,600 | 86.82% | 0.512 | 0.48063 | 0.42084 | 0.42101 | +0.04919 to +0.07020 |
| TweetEval emotion | 2,261 | 1,421 | 67.42% | 0.869 | 0.83161 | 0.82243 | 0.82235 | +0.00443 to +0.01391 |
| TweetEval hate | 2,250 | 2,970 | 50.44% | 0.836 | 0.88235 | 0.95598 | 0.96153 | −0.07932 to −0.06829 |
| TweetEval irony | 2,146 | 784 | 66.96% | 0.988 | 0.60880 | 0.60864 | 0.60893 | −0.00011 to +0.00042 |
| TweetEval offensive | 2,251 | 860 | 77.56% | 0.960 | 0.48804 | 0.48561 | 0.48768 | +0.00132 to +0.00346 |
| TweetEval sentiment | 2,250 | 12,284 | 51.49% | 0.993 | 1.01824 | 1.01895 | 1.01833 | −0.00080 to −0.00064 |

There were **5 wins and 2 losses against unscaled stacking**, with four positive intervals. Against resampling the count was also 5/0/2, but only three positive intervals. For example, scaling closed nearly the entire gap to resampling on AG News. It slightly trailed resampling on emotion. Both hate and sentiment deteriorated against the same votes without scaling.

The [source manifest](calibration-c103.json) pins [TweetEval](https://github.com/cardiffnlp/tweeteval), [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) and [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data). TweetEval provides five related tasks. Banking uses the first 12 categories in Python string order from the training table to bound memory. AG News joins title and body. Strip repeated whitespace and casefold for grouping. Before training, compare train and test text keys and remove 254 matching training rows (235 hate, 10 news, 6 offensive, 3 banking). This uses test input text to check overlap. Test targets are isolated from fitting.

Sample up to 3,000 training records with seed 103 and set aside the usual internal grouped reserve. The reserve remains ungraded. Models refit on the remaining development portion. Reported fit rows reflect group sizes. No validation files entered training. Freeze all exports and test predictions before opening grades. All 26,399 top-class predictions were unchanged by scaling. The ledger records 84 base fits and 41.70 summed fit seconds excluding calibration, loading and replay. No Codex calls on these seven tasks.

## C102 · Historical check

On seven previously studied log-loss tasks, the calibrated stack was better on six against the unscaled stack, four against resampling and six against the historical mean Codex menu score. The comparison reuses [C100](STACKING.md), including exact hashes of the 20 selected Codex forecasts on ten panels. We averaged the two menu scores per split and splits within a task. On Glass, scaling hurt the stack (0.79433 to 0.82610) even while the resulting score beat the historical Codex choice (0.90320). YouTube improved from 0.18062 to 0.12737, with only one held video and no paired interval. Ionosphere's two splits had opposite interval signs against Codex. There were 120 fits and 10.95 summed fit seconds. These known tasks motivated the change and cannot establish general superiority.

## C104 · Why the same intervention can reverse

On AG News, correct reference decisions contributed +0.15866 to improvement and mistakes contributed −0.09887. The average confidence rose from 73.67% to 87.74% at 86.82% accuracy. On TweetEval hate, confidence was already 73.69% at 50.44% accuracy and grew to 76.44%. The +0.01791 contribution on correct rows was outweighed by −0.09154 on mistakes. The number of errors at ≥90% confidence went from 173/432 to 290/680. These are retrospective decompositions. They do not prove which distribution change caused the error.

## Reproduce

Offline checks use only the committed records.

```bash
python -m benchmarks.system.calibration_report
python -m benchmarks.system.confidence_audit
```

For the isolated refit on macOS, use the [pinned packages](../../ml_system/requirements.txt) and a fresh directory. Add `--hide` for existing local copies of the original data. The download stage verifies source hashes. Workers cannot access the network, raw files or held labels. Keep the fitted models and raw examples local.

```bash
python -m benchmarks.system.calibration_study freeze /tmp/superml-calibration
python -m benchmarks.system.calibration_study grade /tmp/superml-calibration
python -m benchmarks.system.confidence_audit --collect /tmp/superml-calibration --output /tmp/diagnostics.json
```
