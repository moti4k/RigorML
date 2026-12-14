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
python -m rigorml solve .rigorml-runs/retention --contract case.json --csv train.csv
python -m rigorml solve .rigorml-runs/retention --predict future.csv --out forecasts.csv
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
- Total cost was 348 pipeline fits, 41.15 seconds summed training calls and 340.79 seconds summed over 58 CLI calls. These durations exclude verification and run concurrently. Full token counts are in the summary. RigorML has programmatic access to the underlying OOF forecasts. Codex sees numeric summaries of the same grid. This measures the selection step. It cannot rank autonomous coding agents or establish a leaderboard score.

### Reproduce C95

```bash
python -m benchmarks.system.decision_report
```

The offline check regenerates prompts, verifies answers against option permutations, checks prediction and grade consistency and rebuilds all comparisons. Training on the original UCI snapshots and launching fresh ballots are separate operations. The exact study used macOS, a local Codex login and the pinned dependencies. New model calls consume quota and can differ. Use an empty directory outside this checkout for each study.

```bash
python -m benchmarks.system.decision_data /tmp/rigorml-study
python -m benchmarks.system.decision_ballot prepare /tmp/rigorml-study
python -m benchmarks.system.decision_ballot votes /tmp/rigorml-study
python -m benchmarks.system.decision_trial freeze /tmp/rigorml-study
python -m benchmarks.system.decision_trial grade /tmp/rigorml-study
mkdir /tmp/rigorml-summary
python -m benchmarks.system.decision_report --collect /tmp/rigorml-study --directory /tmp/rigorml-summary
```

## C96 · Average over uncertain decisions

Choose one policy before exposing any test scores. Repeating the command with a different policy in the same directory fails. Opening multiple test reports for selection consumes that test as development data.

| `--strategy` | What will be served | What it costs |
|---|---|---|
| `transfer` (default for `solve`) | Keep the incumbent unless repeated selection transfers across development blocks | The original grid plus repeated decisions on subsets |
| `pooled` | Best pooled grid score with the incumbent breaking exact ties | Same learners and no resampling |
| `resampled` | Average decisions that win across reweighted development samples | 128 weight draws, up to three active base predictors |

```bash
python -m rigorml solve .rigorml-runs/retention-avg --contract case.json --csv train.csv --strategy resampled
python -m rigorml diagnose .rigorml-runs/retention-avg
python -m rigorml solve .rigorml-runs/retention-avg --predict future.csv --out decisions.csv
```

An alternative to a veto is to ask how different the winner would be if a few typical groups had more influence. Inspired by [Lacoste et al.](https://proceedings.mlr.press/v32/lacoste14.html), assign an independent exponential weight to each development row, group or block of seven observed time units on every draw. Reuse out-of-fold predictions. All examples in a group share one weight. Compute the pooled metric on each draw. Split votes equally across candidates within 1e-12 of the optimum. The resulting shares weight the forecasts. Use probability means for classification, arithmetic means for RMSE, log-space means for log errors and a weighted mean cutoff for F1. Averaging the F1 cutoffs is equivalent to thresholding the mean signed margin at zero. Check the exported rule independently. This finite-grid adaptation is experimental.

The new panel used 16 distinct [UCI sources](decision-c96.json) with one split per task. It does not overlap C95 by source ID. C96 removes PageValues from the shopper data and the continuous stability outcome from the grid task. It keeps equivalent game boards together under rotations and reflections. For YouTube, remove repeated normalized comments and hold whole videos out. Group airfoil rows by geometry, angle and velocity and absences by employee. The two bike datasets use calendar and service information only. The garment task uses declared production inputs. [Transformations and sampling](decision_validation.py)

| Comparator | Wins | Ties | Losses | Net wins / tasks, 95% source interval |
|---|---:|---:|---:|---:|
| Plain Codex menu selection | 7 | 3 | 6 | +0.063 [−0.375, 0.500] |
| Pooled grid | 8 | 3 | 5 | +0.188 [−0.250, 0.625] |
| C95 transfer check | 9 | 3 | 4 | +0.313 [−0.125, 0.688] |
| Existing single or equal triple | 11 | 2 | 3 | +0.500 [0.125, 0.875] |

The largest log-loss improvement over Codex occurred on Glass (0.90320 to 0.81275). The method lost to Codex on Car (0.01410 to 0.01618), Pulsar (F1 0.85263 to 0.84946), Shop, Student, Absence and Garment. On Grid the AUC advantage was just 0.000022. The two required lower bounds vs Codex and pooled selection crossed zero. Existing `run` defaults stay unchanged.

Codex chose twice from the original grid. The resampled policy could combine these options using row-level predictions that the CLI never saw. This control answers whether additional numerical work helps a menu decision under a fixed training budget. It does not compare the two systems on data exploration, autonomous coding or model invention. There were 192 fits totaling 19.79 seconds in the training ledger, plus 32 Codex calls totaling 205.52 seconds. Three choices changed with presentation order. The ledger excludes policy calculation, storage, replay and waiting for idle workers. [Menus](decision-c96-menus.json.gz) · [Votes](decision-c96-votes.json) · [Results and predictor hashes](decision-c96-results.json) · [All comparisons](decision-c96-summary.json)

## C97 · Separate the operating point from the model

After grading, `python -m rigorml diagnose RUN` verifies the saved scores, labels, choices, row order and predictions. It runs without opening a pickle or changing a model. Each paired draw uses the same held rows for all methods. It recomputes each metric before taking the difference. A positive gain always favors the selected method. The ordinary Codex comparator is the mean of two separately graded choices. Averaging the probabilities first would test a different competitor.

For binary F1, take exactly the exported probabilities and compare the selected decision with the standard 0.50 cutoff. This isolates the operating point even when the learner or mixture also changed.

| Panel | Fixed 0.50 | Chosen cutoff | Selected F1 | Gain, paired 95% interval |
|---|---:|---:|---:|---:|
| Bank 271 | 0.2680 | 0.20 | 0.4437 | +0.1757 [0.0974, 0.2576] |
| Bank 811 | 0.3209 | 0.20 | 0.4388 | +0.1180 [0.0422, 0.1945] |
| SMS 271 | 0.8924 | 0.20 | 0.9535 | +0.0611 [0.0283, 0.1014] |
| SMS 811 | 0.8817 | 0.20 | 0.9628 | +0.0811 [0.0497, 0.1184] |
| Pulsar | 0.8333 | 0.3852 | 0.8495 | +0.0161 [−0.0114, 0.0455] |
| Shop | 0.1969 | 0.20 | 0.4267 | +0.2298 [0.1425, 0.3153] |

This is a post hoc analysis on four datasets with six panels. Learn the cutoff only from development predictions for the task at hand. A different prevalence or error cost can change the best decision. On Shop, Codex picked a rule scoring 0.4329 and still beat the selected mixture. A useful component and a winning system are distinct claims.

Across both studies, 3 of 45 panel-level intervals against Codex were strictly positive (Ionosphere 811, Default, Seoul), 1 negative (Concrete 811) and 38 included zero. MPG, Estate and YouTube had a single registered held unit, so there is no interval for those three. Use 2,000 paired draws of rows, whole groups or seven-observation time blocks. Binary F1, ROC AUC and AP exclude one-class draws. These are exploratory pointwise intervals conditional on trained predictors, without a multiple-testing adjustment. Time blocks can remain correlated. Intervals for the net win fraction in C95 and C96 use a different experiment unit, the source dataset. [45 panel records](decision-c97.json)

### Release replay

With the original CSVs, test labels, grades and network masked, the current selector reproduced all 45 development tables. All 16 resampled policies matched the stored weights exactly. Every saved model reproduced its held predictions on reload. With one numerical thread the replay took 6.27 s (C95) and 1.51 s (C96) to audit and recompute the menus, another 0.28 s for all 16 mixtures, and 1.50 s and 0.93 s to open and replay the respective predictor files. These are warm local measurements, excluding model training and process startup. A separate grading pass regenerated all nine public result files byte for byte.

### Replay C96 and C97

The offline commands verify the saved receipts and summaries without credentials. A fresh numerical run needs the archives listed in each manifest. New ballot calls require a signed-in Codex CLI and use account quota. Use the same code revision throughout a fresh study.

```bash
python -m benchmarks.system.decision_report --study c96
python -m benchmarks.system.decision_diagnostics
```

```bash
python -m benchmarks.system.decision_validation /tmp/rigorml-second
python -m benchmarks.system.decision_confirmation /tmp/rigorml-second
python -m benchmarks.system.decision_trial freeze /tmp/rigorml-second
python -m benchmarks.system.decision_trial grade /tmp/rigorml-second
python -m benchmarks.system.decision_report --study c96 --collect /tmp/rigorml-second --directory /tmp/rigorml-summary
python -m benchmarks.system.decision_diagnostics --collect /tmp/rigorml-study /tmp/rigorml-second --reports /tmp/rigorml-summary --output /tmp/diagnostics.json
```

Use `--reports` to validate new diagnostics against the two independent result files in your own summary directory. The individual `diagnose` command works on any completed `solve` directory.
