# Lab Arena

[Quickstart](../../README.md) · [Study protocol](arena16/PROTOCOL.md) · [Scores](../../BENCHMARKS.md#lab-arena) · [Interactive results](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html) · [Machine-readable example](../../examples/arena/workflow.json)

Lab Arena takes a labeled CSV and a small JSON card. It trains strong starting models, finds errors on held-out training folds, tests concrete changes, locks the decision and reproduces the forecasts. Use it when your scoring and serving conditions match the supported tasks below. The default path is local and requires no API key.

## Run one job

Use the [core environment](../../README.md#run-a-real-experiment) from the repository root. Start in an empty directory for each run. The example creates synthetic data for incoming production batches with a hidden interaction between two readings.

```bash
work=$(mktemp -d)
python examples/arena/make.py "$work"
python -m rigorml lab arena run "$work/run" "$work/train.csv" examples/arena/card.json \
  --stop freeze > "$work/receipt.json"
key=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$work/receipt.json")
python -m rigorml lab arena grade "$work/run" "$work/train.csv" --expect "$key"
python -m rigorml lab arena verify "$work/run" "$work/train.csv" --expect "$key"
python -m rigorml lab arena predict "$work/run" "$work/train.csv" "$work/query.csv" "$work/predictions.csv" --expect "$key"
```

Open `$work/run/report.html`. In the example the supplied model scored 0.35201 log loss, the stronger starter 0.26261 and the selected blend 0.24302 on 92 unseen batches. These are synthetic data. Changing the data or implementation can change the decision. Use `--backup` on predict for the original model. Without `--stop freeze` the run grades immediately and prints the receipt as part of the summary.

## Bring a task

Copy [card.json](../../examples/arena/card.json). Fill in the goal, source family, decision unit, data origin, availability at prediction, failure cost and budget. Keep a separate final test outside this CSV. If you have no data, [plan a small acquisition experiment](../../skills/ml-research/references/fieldwork.md) first. Use a fixed family ID for related datasets.

| Domain | Input and split | Additional starting model |
|---|---|---|
| `table` | 1–256 columns, numeric or categorical. Choose `iid`, `group` or `time`. | Logistic or ridge, histogram boosting and a 50/50 mean form the core portfolio in every domain. |
| `text` | Short documents in string columns. Remove IDs and disallowed text at source. | Fold-fitted word and character TF-IDF paths. |
| `waveform` | One completed trace per row with numeric samples in lexical column order. | Raw standardized samples with local differences and response summaries. |
| `image` | One flat square grayscale raster per row, zero-padded column numbers in scan order. | Local pooled values and gradient magnitude. |
| `forecast` | `time` split with an observed time column, optional `series` and `gap`. Set `period` in observed ticks. | Boosting with lagged observed inputs, age indicators for unavailable lags and cyclic phase. |
| `ranking` | Whole unseen slates. Use `task=regression`, `metric=ndcg10`, `split=group` and a query key. | Within-query centered features. A pointwise model is evaluated by equally weighted NDCG@10 across slates. |

Use `classification` with log_loss, brier or accuracy, or `regression` with rmse or mae. Predictors exclude the target, role columns and `drop`. Mark string-like numbers explicitly with `categorical`. Classification labels are sorted on search rows and recorded with the probability column order in `decision.json`. Ranking needs at least two candidates per slate and nonnegative relevance. A zero-relevance slate scores zero. Ratings data represent ranking among previously rated items. This supplies no evidence about recommendations on a whole catalogue.

Arena expects 60–150,000 labeled rows, up to 6M raw cells and 2–32 classification labels. The dense booster has a 16M encoded-cell limit. Small CPU jobs are the tested scope. The input card documents availability. Verify it against raw event and label clocks. For delayed outcomes, nonuniform purging or an unrestricted custom training script use [Lab](LAB.md) and its explicit clock controls. For trading, decisions involving intervention, raw video, LLM tuning, multi-output and project-specific metrics use the [native evaluator](../../GUIDE.md#choose-an-adapter).

Use a known forest or linear control in the card. From Python, `start(d, domain, family=..., control=estimator)` and `Bank(d, state, control=estimator)` accept the same deterministic, cloneable sklearn estimator, trained on sparse encoded features within each fold. A custom classifier must expose `classes_` and `predict_proba`. Keep the estimator definition and its own serving code. For a trusted arbitrary baseline, `protect(d, domain, incumbent, challenger, screens=...)` takes two aligned **check** prediction matrices, tries fixed weights of 0, 0.5 and 1 and returns the locked challenger weight. Pass the count of screened alternatives. Keep audit labels out and apply the weight to fresh predictions separately.

## What happens inside

```mermaid
flowchart LR
  T[Task and split] --> S[Starter portfolio]
  S --> D[Search fold errors]
  D --> A[Residual diagnosis]
  D --> B[Studies and failure history]
  D --> C[Independent representation]
  A --> R[Paired retraining]
  B --> R
  C --> R
  R --> K[Selection on check]
  K --> L[Freeze decision and predictions]
  L --> V[Cold replay]
  V --> H[Audit once]
  V --> P[Predict or restore backup]
```

1. **Contract.** Reserve the last 20% of independent units for audit and the preceding 20% for check. The first 60% supplies search fits. Group identical inputs for IID, keep whole declared groups together, or preserve timestamp ties and a gap in distinct time ticks. Forward folds require an initial history. Use explicit group identifiers for linked records and inspect near duplicates separately.
2. **Control.** Fit preprocessing inside each discovery fold. Compute residuals of the supplied model when present. Otherwise use the better simple linear or boosted learner on search. The portfolio also compares a fixed average and optional specialist. A production run protects the user's own model with a paired check.
3. **Proposals.** Three mechanisms cover residual patterns, source-backed alternatives and an independent analogy. Tried ideas include [randomized partitions](https://link.springer.com/article/10.1007/s10994-006-6226-1), [random Fourier features](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html), [word bigrams](https://aclanthology.org/P12-2018/) and a raw input path plus per-row gain normalization inspired by [divisive normalization](https://www.nature.com/articles/nrn3136). These are small executable adaptations. The [source map](../../ml_system/arena/agents.py) records where transfer can fail. The inventor works within registered operators. Use Lab author mode to investigate genuinely new code.
4. **Matched test.** Refit the parent and change on search only. For interactions also test both marginal encodings. Compare the candidate and a fixed half blend to the unmodified strong starter. Keep rejected trials and discovery fingerprints. Changes learned from residuals are selected on development data.
5. **Time.** The seconds budget is a scheduling target. Aim for 20% starting models, 40% trials, 25% paired confirmation and 15% reproduction. Share unused starter time with exploration. Fit each branch once if the cap and time allow, then favor larger gain, low cost and different predictions. Confirmation checks occur alongside trials. A running CPU fit, fallback or final replay may overrun. Inspect `over_budget` and `skipped`. Use an external process limit for a hard deadline.
6. **Decision.** `--gate guarded` uses a margin of 0.5% by default and a positive lower bound adjusted for the planned comparisons. Resample whole units, with circular blocks for time. `--gate stable` requires the margin on both check halves. `--gate open` uses the margin alone. The latter two are research options. Set `purpose` to `contest` before changing the gate around a supplied model. Intervals describe conditional uncertainty given the fits. Screening on check and shared source families can invalidate naive generalization claims.
7. **Replay and feedback.** Save the receipt outside the run, reproduce the selected, backup and strong forecasts and score the locked predictions. `predict` refits the recipe on the original search rows under the recorded dependency versions, then checks the old predictions before writing new rows. Supply the original CSV and new predictors plus required split keys. Use strictly later times or unseen whole groups. No pickle loading. For a new all-data refit, keep its result separate from the measured export.

## Try a specialist on small problems

Add `"specialist": true` to the top level of the card. Reserve five trials to compare four regular changes and one domain-specific alternative. This uses one slot from the existing cap. The default stays off. The new operators were tested on [twelve further tasks](arena16/transfer/PROTOCOL.md) after reading six independently authored solutions.

* For complete waveforms, compare an SVM on raw, shape, difference, frequency and dilated filter kernels. This is inspired by the [ROCKET](https://arxiv.org/abs/1910.13051) and [MiniRocket](https://arxiv.org/abs/2012.08791) approaches to convolution features. The transform consumes the full sample, so it cannot make a within-trace streaming decision.
* For small table regression, compare a [Matérn Gaussian process](https://scikit-learn.org/1.7/modules/gaussian_process.html) with per-feature scales. A boundary warning calls for investigation on fresh data.
* For chronological regression, fit regularized lag effects with shrinkage chosen on earlier folds. This did not improve either tested series.

The caps are 900 search rows and 5,000 total rows, 16–128 columns for waveform classification, and at most 32 for regression. Evaluate categorical expansions and memory before increasing scale. In the follow-up, two smooth regression tasks account for most of the average improvement. Preserve an independent control.

## Which policy to use

| Policy | Decision |
|---|---|
| `adaptive` | Offline default. Use up to the number of registered changes specified by `trials`. |
| `strong` | Stop at the starter portfolio and keep the baseline available. |
| `uniform` or `random` | Round robin in original or seeded shuffled order within branch. Use as controls. |
| `direct` | One opt-in Codex call chooses the first experiment. |
| `panel` | Mathematician, researcher and inventor nominate independently. A skeptic flags a risk and an engineer chooses the first test. Five isolated Codex CLI calls. |

Only the two hosted options require a logged-in CLI. They send aggregate fit statistics, method descriptions and optionally public references to the selected host. No raw CSV, column names, source IDs of the task or held scores are included by this adapter. Consider whether aggregates or retrieved sources are sensitive before enabling hosting. `--library` adds an offline semantic lookup, excluding the named family and any `exclude` aliases, to the research packet. In offline mode the matches are available to review in `proposals.json`. `--model` chooses a CLI model. A failed hosted call falls back to the starter portfolio and is recorded as such.

To keep measured development evidence, run `python -m rigorml lab arena remember "$work/run" "$work/train.csv" "$work/memory.jsonl" --expect "$key"`. On a new task pass `--memory PATH` to inspect prior wins, harms and unclear effects under a matched metric, model and error profile. `--experimental-transfer` opts into reordering adaptive or uniform trials. The initial transfer test had two harmful changes and no wins. Leave ranking in observation mode until independently validated. Avoiding repetition of a single source is the caller's responsibility when family aliases are ambiguous.

## Read the artifacts

| File | Question |
|---|---|
| `proposals.json` | What did discovery reveal? Which methods and source assumptions are applicable? |
| `nominations.json` | Did the requested agent answer? How much did each call cost? |
| `decision.json` | Which changes were tested, how did the incumbent evolve, what did it cost, and how can we refit? |
| `forecasts.npz` | Which numerical predictions were sealed before grading? |
| `report.html` and `audit.json` | Did the recorded choice improve on fresh units, and where did it fail? |

The receipt detects changes relative to a separately saved hash. This is a trusted local workflow with logical label masking. Use process-level isolation for untrusted training code. Do not publish a run containing private data, labels, fields, predictions or work descriptions.

## Execution sensitivity

Run `python -m rigorml execution /path/to/archives benchmarks/system/loops/markets.json output.json --cost 0.001`. The [manifest](loops/markets.json) pins 40 five-minute historical Polymarket windows from [the public archive](https://huggingface.co/datasets/predict-quant/poly-btc-orderbook). Supply the verified ZIPs separately, following the [data instructions](LOOPS.md#execution). No live order interface is involved.

The probe measures equal-price sell volume in the next two seconds conditional on a fresh book and an unchanged bid at arrival. It changes latency (250/550 ms), assumed queue ahead (0.5/1/1.5 times displayed volume) and subsequent midpoint horizon (250/1,000 ms). The forecast uses only decision-time inputs. A fixed high-probability threshold is learned in the earlier windows. A hypothetical per-unit cost is deducted from the conditional mark only. The optional `available_at` helper aligns a second feed as of decision time while respecting receipt time, source delay, late updates and a freshness bound.

In the [measured reference scenario](arena16/execution.json) at 250 ms and one displayed queue, 27 of 687 later opportunities reached the volume proxy. With different queue assumptions the counts were 45 and 20. Six one-second marks were negative. The high-probability subset had 4 negative marks in 10 events, elsewhere 2 in 17. Conditional sample sizes are small. The twelve scenarios share observations. These snapshots cannot establish queue priority, actual fills, fees, final settlement, executable profit or cross-venue alpha. [Research on latency and adverse selection](https://arxiv.org/abs/1610.00261) motivates testing the assumptions separately.
