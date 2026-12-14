# From a question to a tested change

[Quickstart](../../README.md) · [Notebook plans](../campaign/NOTEBOOKS.md) · [Experiment register](../../experiments/journal.md) · [All benchmarks](../../BENCHMARKS.md)

**Start with a decision.** Which prediction will be made, with which inputs, at what instant, for which independent unit and under which metric? Put assessment rows aside before using these commands. The investigation is local. It never uploads a CSV, executes a downloaded notebook or asks a model to assign a score.

## Investigate a development set

With Python 3.12 and the [pinned packages](../../ml_system/requirements.txt), run these from the checkout. This example assumes that customers are independent sources, `record_id` is a row key, and `cancelled` is a categorical label.

```bash
python -m rigorml investigate "Predict cancellation for new customers" \
  --csv development.csv --target cancelled --task classification --metric log_loss \
  --group customer_id --id record_id --k 5 --html study.html > plan.json

python -m rigorml probe --plan plan.json --csv development.csv \
  --group customer_id --html results.html > results.json
```

1. **Research the task first.** Retrieve related mechanisms, assumptions, controls, primary papers and conflicting team reports using the task contract before loading the CSV. Use `--available` or `--unavailable` to record verified capabilities. The built-in search is offline. For a new topic, read the original study and inspect its splits, baselines and ablations before registering an extra experiment. Use [the research skill](../../skills/ml-research/SKILL.md) for this step.
2. **Profile only development data.** Inspect distributions, missingness, tails, imbalance, repeated inputs, contradictory labels, possible IDs, copied columns and reversible target proxies. The profile includes the 25 strongest absolute correlations of at least 0.9 among up to 64 sorted nonconstant numeric predictors. See `pair_coverage` for the names. Histograms and category counts avoid displaying actual example rows. Treat the report as project data because column names and aggregate statistics may be sensitive.
3. **Choose a validation boundary.** Keep source keys, time and identifiers out of the model inputs. Repeated input vectors are a diagnostic. Check whether they actually identify the same source. Pass `--contrast later.csv` for an additional unlabeled development slice with the same predictor and role columns. Group overlap blocks a new-source comparison. A chronological comparison allows a known source at a later time.
4. **Register up to K changes.** Use the observation, control, intervention, cost, split, requirements and falsifier on each card. Resolve audits separately. Look at `local_test`, `reports` and `code` separately. They answer what happened here, what another team observed, and where a call appears. A blocked plan has no trainable proposals, emits the review JSON and exits with status 2. More hypotheses than the evidence supports would waste the budget.
5. **Run paired probes.** A plan is bound to the schema and a fingerprint of all row values including multiplicity. JSON edits or changed data require regeneration. These checks detect accidental changes. They do not authenticate the publisher. Use `--iid` only after confirming independence outside exact input repeats, or repeat the plan's `--group`. A CSV with equal inputs across distinct declared sources needs a source review first.

Use `--exclude` repeatedly for the current challenge and its aliases. Use `--no-notebooks` to omit code examples. For blind evaluations, keep exact-task material out of external reading too. Recorded source filters cannot guarantee that a model has never seen a task.

### Time-ordered data

```bash
python -m rigorml investigate "Forecast next-day store demand" \
  --csv history.csv --target demand --task regression --metric rmse \
  --time date --group store --available target-history --k 6 > temporal.json
```

Without a second slice, `--time` makes an early/late development comparison around the 80th percentile and keeps equal times together. The report checks chronology, simultaneous records, lag-one correlation for eligible regression series and marginal shift. Numeric fields use the two-sample KS distance. Categories use total variation and unseen mass. The 0.2 flag is a descriptive heuristic. Changes in label prevalence or in a conditional relationship need further evidence.

The generic probe refuses temporal tasks. Use [rolling evaluation](TEMPORAL.md), record input release times, purge labels that cross cutoffs and compare at the actual horizon. A successful forecast alone says little about execution costs.

## What runs under the plan

[Probe](../../ml_system/probe.py) has eight explicit interventions. They cover stronger L2, robust numeric scaling, missing indicators, rare-level pooling, numeric pair products, distance-weighted neighbors, extra trees and histogram boosting. Unsupported hypotheses retain a reason in `skipped`. A plan with no runnable changes stops. The command accepts no estimator code from a plan.

| Choice | Protocol |
| --- | --- |
| Baseline | Median imputation, standardized numeric columns, categorical mode imputation and one-hot encoding, logistic C=1 or ridge α=1 |
| Evaluation | Three grouped folds per seed, 271 and 811. Stratify classification. Every development row gets one out-of-fold prediction per repeat. Learn all transforms on the fit portion. |
| Metrics | Pooled accuracy and log loss, or RMSE and MAE. A positive gain always favors the change. |
| Budget | Six fits for the control plus six per tested change. Up to 15,000 rows and an estimated 12.5 million dense design elements. Check actual RAM separately. |
| Decision | A positive primary gain on both repeats earns follow-up. Repeated partitions or fit warnings trigger review. Keep mixed results, adverse metrics and unsupported tests in the record. |

Both repeats use the same observations. Model selection, the earlier diagnostics and the small candidate panel can bias the estimated gain. Freeze finalists before a fresh source, time or task holdout. The report contains prediction digests and per-fold counts. It exports no fitted model.

### Worked example with five proposed tests

[OpenML 11](https://www.openml.org/d/11) has a physical interaction between loads and distances. We used the 500 development rows of the first eligible grouped split at seed 271. We excluded this task from the linked local study. The 125 remaining rows played no role in the five comparisons. The [C88 receipt](probe-c88-results.json) preserves both validation runs.

| Intervention | Accuracy change, seed 271 | Accuracy change, seed 811 | Interpretation |
| --- | ---: | ---: | --- |
| Pair products of standardized inputs | +3.6 pp | +3.8 pp | Lower log loss on both repeats |
| Distance-weighted neighbors | 0.0 pp | +0.6 pp | Worse log loss on both repeats |
| Extra trees | −1.0 pp | −2.2 pp | Lost twice |
| Histogram boosting | −1.8 pp | −0.4 pp | Lost twice |
| Tenfold L2 | −0.4 pp | −0.2 pp | Lost twice |

The shared baseline required 36 total fits instead of 60 independent fits. Products make interactions representable by a linear head. A separate comparison with just the two load–distance products would test whether the physical structure explains the gain. This example reuses development data from the study below.

## What changes when Codex sees more evidence?

The [ten classification datasets](planning-c86-data.json) are a purposeful sample from [OpenML-CC18](https://www.openml.org/search?id=99&type=benchmark). We froze the input files, split policy, menu and promotion rule before scoring. The model chose two challengers to logistic regression from six fixed pipelines. The evaluator fitted the baseline and both choices on the same three inner folds, selected by pooled accuracy with stable ties, and refitted the winner once. Exactly ten logical fits per condition. Equal feature vectors stay together. Shared books or sites also stay together on tasks 458 and 188.

| Context shown in C86 | Mean held accuracy ↑ | Mean held log loss ↓ |
| --- | ---: | ---: |
| Plain Codex, task description and dimensions | 82.8885% | 0.53088 |
| Earlier RigorML brief (C83) | 82.8860% | 0.53048 |
| Brief plus fit-only investigation summary (C85) | 82.8660% | 0.53125 |

The added summary tied plain on nine tasks and lost on one. Its mean paired accuracy change was −0.0225 percentage points, with a 95% resampling interval from −0.0676 to 0.0000. It also trailed C83. The default stayed unchanged. More background rarely changed the final model in this menu.

- The subject was `gpt-6.3-astra` under Codex CLI 0.177.3, low reasoning effort. One structured choice per anonymized case. Each call covered ten cases. Two seeds, two menu orders and three conditions produced 120 decisions. There was no tool use, solution-code retrieval, or held score feedback during selection. This measures a constrained planning decision. It does not evaluate unrestricted coding agents, the entire new archive, or MLE-bench placement.
- Costs differed in input tokens and wall time. Sharing identical task, split, seed and recipe fits reduced 1,200 logical fits to 224 physical fits. Another 53 fits isolated the effects of L2 and interactions. All 76 refitted label vectors matched their archived digests. Both interaction fits on task 1475 reached the iteration cap. Neither was an agent-selected final model.
- Against the linear control, pair products improved accuracy on 8/10 tasks by a mean 2.0073 pp across all ten. The interval included zero. Mean log loss worsened by 0.30491. Use `python -m rigorml measured interactions` to inspect every reversal. Stronger regularization lost about 0.315 pp on average.
- We average both orderings and seeds within a task. Intervals use 20,000 paired resamples of the ten tasks. Each task contributes once. Two splits from the same task do not create two independent experiments.

[Prompts](planning-c86-prompts.json.gz) · [Choices and usage](planning-c86-votes.json) · [Prediction digests and fit counts](planning-c86-results.json) · [Paired summary](planning-c86-summary.json)

### Optional ten-fit pilot

```bash
python -m rigorml pilot --csv development.csv --target cancelled \
  --group customer_id --id record_id --predict inputs.csv --out labels.csv
```

This separate accuracy-only screen tries logistic regression, RBF SVM, extra trees and histogram boosting on one fold, keeps two, finishes the other two folds and refits both. It permits an equal probability average if out-of-fold accuracy improves by at least 0.001. Output labels follow the input order. The prediction CSV must have the same predictors and no target.

C87 reused the 20 task/seed panels. The average was selected seven times. Accuracy rose from 82.3311% for the stronger inner single to 82.6505% for the policy, below plain Codex at 82.8885%. Mean log loss fell from 0.53148 to 0.52922. Both intervals against the single included zero. All 200 fits were repeated, with matching probability digests. This optional experiment leaves the default selection policy unchanged. [Runs](planning-c87-results.json) · [Intervals](planning-c87-summary.json)

## Reproduce

The first command below downloads public data. Subsequent evaluation uses the recorded choices, so no account or model calls are needed. Compare the JSON with the receipts linked above.

```bash
python -m benchmarks.system.planning_c86 .rigorml-runs/panel --fetch
python -m benchmarks.system.planning_c86 .rigorml-runs/panel --votes benchmarks/system/planning-c86-votes.json
python -m benchmarks.system.planning_c86 .rigorml-runs/panel --report .rigorml-runs/panel/results.json
python -m benchmarks.system.planning_race .rigorml-runs/panel .rigorml-runs/panel/race.json
python -m benchmarks.system.probe_c88 .rigorml-runs/panel --html balance.html
```

## Research basis

The [eight reading records](../campaign/investigation-papers-c85.json) preserve the comparison, locator and limitation for each source. [NIST's exploratory analysis guide](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm) and [Voyager](https://idl.uw.edu/papers/voyager) motivate reviewing distributions and multiple views. [Datasheets](https://arxiv.org/abs/1803.09010) motivates checking collection conditions. [Roberts et al.](https://doi.org/10.1111/ecog.02881) address validation under dependence. [Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) motivate a separate assessment after selection. [The leaderboard study](https://proceedings.neurips.cc/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html) and [label shift analysis](https://proceedings.mlr.press/v80/lipton18a.html) caution against diagnosing a gap from one number. [Sequential falsification](https://proceedings.mlr.press/v267/huang25n.html) motivates stating failure criteria. RigorML does not implement that paper’s formal sequential testing procedure.
