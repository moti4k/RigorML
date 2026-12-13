# Choosing what to serve

[Home](../../README.md) · [Benchmarks](../../BENCHMARKS.md) · [Protocol](../../experiments/journal.md) · [Replay implementation](decision_report.py)

Three models can agree on a ranking yet need very different decision thresholds. The `solve` command tests the prediction rule independently of the training recipe. A model can win by itself, in a mixture or with a different probability scale. Save both the score and the deployed rule.

## Run on your data

Install [the runner dependencies](../../ml_system/requirements.txt) and run from the checkout. Save a contract as `case.json`. This example assumes that every row is a prediction made before the customer outcome and that users must stay together.

```json
{
  "task": {
    "name": "retention", "target": "retained", "metric": "f1",
    "split": "group", "group": "customer_id",
    "features": ["plan", "tenure", "tickets"], "categorical": ["plan"]
  },
  "search": {"seed": 42, "folds": 3, "minimum_gain": 0.001}
}
```

```bash
python -m superml solve .superml-runs/retention --contract case.json --csv train.csv
python -m superml solve .superml-runs/retention --predict future.csv --out forecasts.csv
```

- Supply the complete labeled source once. The runner reserves an outer quarter before model fitting. Preserve any separate final test. Use a new directory for new data or policy. Repeating the same command validates the saved run and charges no further fits.
- Strict isolation requires macOS sandbox-exec or Linux Bubblewrap. Use `--hide FILE` for additional copies. Explicit `--isolation phases` is available for trusted local experimentation without operating system isolation. Old files, untrusted joblib objects and arbitrary user programs are outside the trust boundary.
- `split` accepts `iid`, `group` or `time`. For time provide a sortable date or numeric time column in `time` and an appropriate integer `gap` in unique time units. Precompute only information available at the prediction clock. For horizons longer than one step, check label availability and set the gap accordingly. The runner cannot infer a label delay from column names.
- The default tabular models use a sparse linear estimator, Extra Trees and histogram boosting. A `text` field selects three word and character pipelines for single-column classification. A list of regression targets compares independent and shared tree partitions with boosting. Declared calendar fields enable an explicit calendar comparison. Use three compatible registered `search.candidates` to override the menu, keeping the registered baseline first.
- Three folds cost nine development fits and three refits on the entire development portion. Each training pipeline counts once, including a multi-output wrapper. The saved model excludes the test labels and trains on the development portion only. `--predict` uses the original feature order and refuses to overwrite an existing output. Only load trusted runs. Checksums catch changes and cannot authenticate a pickle.
- `result.json` contains held metrics. `decision.json` has the full development menu, validation sizes, transfer scores and veto reasons. `solution/predictor.joblib` keeps only the active members. `solution/selected.parquet` stores test predictions in original row order. Classification outputs include the class decision and distinct probability columns. Binary F1 uses the second sorted label as positive and a strict greater-than cutoff. Map labels explicitly before training.

## C95 · Policy and measurement

The grid has three singles, nine pair blends and one equal triple. It expands to 52 choices for F1 (cuts 0.20, 0.35, 0.50, 0.65), 39 for log loss (temperatures 0.7, 1, 1.4) or 23 for log-scale errors (also try mixing after log or log1p). Accuracy, ROC AUC, average precision and RMSE use 13 choices. Every candidate uses identical folds. Compute pooled metrics on concatenated out-of-fold predictions. A temperature raises probabilities to the reciprocal power and renormalizes each row. This is a fixed grid motivated by [temperature scaling](https://arxiv.org/abs/1706.04599) and [F1 threshold research](https://arxiv.org/abs/1402.1892). Neither paper validates this grid for your data.

The incumbent chooses the best single or the equal triple using a margin and fold majority. The challenger maximizes pooled utility over the grid. Recompute both choices with one development fold omitted, then compare them on that fold. On time tasks train the selectors on strictly earlier folds. To replace the incumbent, require improvement beyond the declared margin in pooled units, positive pooled transfer and wins on a strict majority of transfer windows. The base training samples overlap. Use this check to diagnose sensitivity. Only the disjoint outer evaluation measures the selected model. [Selection bias](https://www.jmlr.org/papers/v11/cawley10a.html) can still arise from choosing among many experiments on the same benchmark.

### What changed on held data

| Comparator | Wins | Ties | Losses | Net wins / tasks, 95% source interval |
|---|---:|---:|---:|---:|
| Plain Codex menu selection | 3 | 9 | 4 | −0.063 [−0.357, 0.286] |
| Existing single or equal triple | 9 | 6 | 1 | +0.500 [0.143, 0.786] |
| Always take the pooled optimum | 1 | 11 | 4 | −0.188 [−0.429, 0.071] |

The policy improved on the existing control, especially on the two F1 tasks. Bank rose from 0.29423 to 0.44128 and SMS from 0.91962 to 0.95813. Both switched to 0.20 and also changed composition. Plain Codex matched both results. The only loss to the incumbent was German credit (log loss 0.500003 to 0.500070). On concrete the new rule improved RMSE from 6.901 to 6.603, behind Codex at 6.523. Tight vetoes missed several small gains. No default promotion.

### Evidence and limits

- [Data and SHA256](decision-c95.json) · [Preparation](decision_data.py) · [Menu tables](decision-c95-menus.json.gz) · [Codex choices](decision-c95-votes.json) · [Held results](decision-c95-results.json) · [Per-task comparisons](decision-c95-summary.json).
- Six classification, three tabular regression, three chronological and four text tasks. Group repeated inputs, variants of the same building, concrete mixes or normalized messages where specified. Sample 5,000 rows each on Bank and MAGIC. Drop Bank's call duration and the estate listing ID. Appliances uses current readings to predict the reading one hour later with a one-day split gap. These are local UCI experiments. Some datasets appeared in past research. The public tables and links identify the data versions. No raw examples are distributed.
- The plain model (`gpt-6.3-astra`, low effort) chooses a row from an anonymous table with the model names, weights, transformation, fold sizes, pooled, fold and subset scores. No tools, solution IDs or held outcomes. Different orders changed 4 of 29 decisions. The two answers are graded separately. Average scores over orders and splits for each task. A win is a strictly better task metric beyond 1e-10. Resample 14 source IDs 10,000 times keeping three sentiment domains together. Use raw metrics only within a task. These intervals describe variation across the selected sources.
- Total cost was 348 pipeline fits, 41.15 seconds summed training calls and 340.79 seconds summed over 58 CLI calls. These durations exclude verification and run concurrently. Full token counts are in the summary. SuperML has programmatic access to the underlying OOF forecasts. Codex sees numeric summaries of the same grid. This measures the selection step. It cannot rank autonomous coding agents or establish a leaderboard score.

### Reproduce C95

```bash
python -m benchmarks.system.decision_report
```

The offline check regenerates prompts, verifies answers against option permutations, checks prediction and grade consistency and rebuilds all comparisons. Training on the original UCI snapshots and launching fresh ballots are separate operations. The exact study used macOS, a local Codex login and the pinned dependencies. New model calls consume quota and can differ. Use an empty directory outside this checkout for each study.

```bash
python -m benchmarks.system.decision_data /tmp/superml-study
python -m benchmarks.system.decision_ballot prepare /tmp/superml-study
python -m benchmarks.system.decision_ballot votes /tmp/superml-study
python -m benchmarks.system.decision_trial freeze /tmp/superml-study
python -m benchmarks.system.decision_trial grade /tmp/superml-study
mkdir /tmp/superml-summary
python -m benchmarks.system.decision_report --collect /tmp/superml-study --directory /tmp/superml-summary
```
