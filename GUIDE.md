# RigorML field guide

[Home](README.md) · [Benchmarks](BENCHMARKS.md) · [Core runner](benchmarks/system/README.md) · [Research](benchmarks/campaign/README.md)

Start with the task and the cost of a wrong answer. Ask your agent to write down the prediction unit, decision time, target, allowed inputs, metric, baseline and budget. If a number can change the decision, capture how to recompute it.

## Start here

| I have… | What to do next |
|---|---|
| A labeled CSV and a limited time budget | [Lab Arena](benchmarks/system/ARENA.md) trains and compares a portfolio, checks interventions, seals the decision and replays its forecasts. |
| Labeled rows or out-of-fold predictions | [Locate recurring errors and test one feature change](benchmarks/system/DEEP-EDA.md). Keep a separate final evaluation. |
| A set of possible approaches | [Separate independent design, source reading and ranking](benchmarks/system/IDEAS.md). Try the [feedback example](examples/ideas) and keep your initial solution. |
| A problem statement | [Plan a source review](skills/ml-research/references/fieldwork.md) and register a separate first attempt. |
| No usable sample | Run `python -m rigorml research start "public topic" .rigorml-runs/needs --data missing`. Compare collection, public data, partners and licensed options. |
| Too few labels | Start with `--data thin`. Estimate the value of more labels with a held sample and a random acquisition control. |
| A working model | [Preserve its predictions](benchmarks/system/CHALLENGE.md) and inspect residuals before opening a related solution. |
| Binary examples or complete waveforms | [Resume up to 16 trials](benchmarks/system/LOOPS.md#use-it-on-your-own-data) and compare with a strong starting model. |
| Completed experiments | [Trace a policy change](benchmarks/system/LOOPS.md#learning-across-tasks) before spending more compute. |
| Historical market events | [Audit execution assumptions](benchmarks/system/LOOPS.md#execution) before optimizing a forecast. |

## Upgrading an existing installation

The repository moved to [moti4k/RigorML](https://github.com/moti4k/RigorML). Keep your checkout and existing run folders. Update an old `origin` with `git remote set-url origin https://github.com/moti4k/RigorML.git` and pull with `git pull --ff-only`.

- **Python** · Use `python -m rigorml`. Existing `python -m superml` commands, environment variables and receipt schema identifiers still work. For a sealed run, use the exact source revision and dependencies that created it. Published releases through 1.6.0 retain their original file names and checksums.
- **Codex** · [Run the installer again](.codex/INSTALL.md#update-or-remove) with the same project or user scope. Choose `using-rigorml` in the skills menu.
- **Claude Code, Cursor and Gemini** · Disable the old plugin before installing `rigorml` from the [current checkout](#agent-integrations). For Claude Code, use `/rigorml:ml-plan`.
- **OpenCode** · Existing links to `superml.js` point to a compatibility export. Use [the new links](.opencode/INSTALL.md) for a fresh installation.

## Agent integrations

| Host | Setup | First request |
| --- | --- | --- |
| Codex | [Link skills](.codex/INSTALL.md) to one project or all projects | `$using-rigorml` followed by the brief |
| Claude Code | [Marketplace commands](README.md#add-rigorml-to-your-agent) or `claude --plugin-dir /absolute/path/to/rigorml` | `/rigorml:ml-plan` followed by the brief |
| OpenCode | [Local plugin and skills](.opencode/INSTALL.md) | Request `ml-competition` |
| Cursor | [Local plugin manifest](.cursor-plugin/plugin.json) | Start with `using-rigorml` |
| Gemini CLI | [Extension manifest](gemini-extension.json) and [skill list](integrations/GEMINI.md) | Name the skill in your request |

The primary integrations are Codex and Claude Code. The others have configuration files and have not received the same release checks. Claude loads the router through a [session hook](hooks/hooks.json) and includes [ml-expert](agents/ml-expert.md). See the host documentation for [Codex skill discovery](https://developers.openai.com/codex/skills) and [Claude Code plugins](https://code.claude.com/docs/en/plugins).

The skills work with an existing codebase. To run the included Python tools, keep a local checkout, install the [core packages](README.md#run-a-real-experiment) and tell your agent its location. Run the commands below from that checkout. The default CLI never starts a paid agent session. Live review and refinement scripts use the account configured in the corresponding host.

## Investigate a table

Run `python -m rigorml eda demo .rigorml-runs/eda` for a local walkthrough. Open `report.html` and inspect the original errors, ranked dependencies and matched checks. For your own data, set aside the final test and pick a [split contract](benchmarks/system/DEEP-EDA.md#choose-the-split).

```bash
python -m rigorml eda scan dev.csv .rigorml-runs/check \
  --task classification --target churn --split group --group account
python -m rigorml ideas rank "Churn for new accounts" \
  --proposals .rigorml-runs/check/proposals.json --limit 6
```

Pick a policy before opening the results. Use the original reference for a paired follow-up on independent units. For a fitted model, [supply aligned predictions](benchmarks/system/DEEP-EDA.md#bring-your-model) to locate failures. [Agent instructions](examples/eda/workflow.json)

## Improve a first attempt

[Read a mechanism and its limitations](benchmarks/system/PAPERS.md), register the smallest informative experiment and preserve the first predictions. For independent table rows or complete time series labels, [try the classification workflow](benchmarks/system/REPAIR.md). For short-horizon prices, [stress-test a recorded quote stream](benchmarks/system/CROSSING.md). Use a separate chronological or grouped protocol for repeated observations.

## Compare a local portfolio

Run `python -m rigorml lab arena --help`. Copy the [example card](examples/arena/card.json) or follow the [machine workflow](examples/arena/workflow.json). Use `--stop freeze` to export a receipt before scoring. A time split requires actual feature availability at each prediction. Supply complete slates for ranking. Keep agent calls, specialist fits and history-based reordering opt-in. The [decision guide](benchmarks/system/ARENA.md) covers controls, new rows and paired uncertainty. For an unrestricted agent-written pipeline continue to Lab below.

## Run independent experiments

Use [Lab](benchmarks/system/LAB.md) to compare a working control and two independent proposals. Start with the [local example](benchmarks/system/LAB.md#run-the-complete-local-example). Inspect [diagnostic coverage](benchmarks/system/SPECIALISTS.md), [retrieval and exclusions](benchmarks/system/SEMANTIC.md) and the [actual trade-offs](benchmarks/system/LAB-RESULTS.md). Choose the purpose before training. A competition can tolerate an uncertain result that a production deployment would decline.

## Choose a workflow

| Decision | Skill | Output to request |
| --- | --- | --- |
| Where to start | [using-rigorml](skills/using-rigorml/SKILL.md) | Route the request using the evaluator, constraints and past runs. |
| What the evidence says | [ml-research](skills/ml-research/SKILL.md) | A source, comparator, mechanism, uncertainty and cheapest transfer test for each idea. |
| What a top team actually implemented | [ml-competition](skills/ml-competition/SKILL.md) | A dependency graph with code locations, missing steps and alternatives that failed. |
| How to evaluate | [ml-plan](skills/ml-plan/SKILL.md) | A split, inference-time schema, primary metric, budget and stop rule. |
| What can silently break | [ml-verify](skills/ml-verify/SKILL.md) | Hand-checked metric, leakage probes, train–serve checks and restoration test. |
| What failed | [ml-debug](skills/ml-debug/SKILL.md) | A minimal reproducer and a check that distinguishes competing explanations. |
| What happened | [ml-experiment](skills/ml-experiment/SKILL.md) | A preregistered comparison followed by observed results and scope. |
| What to run next | [ml-iterate](skills/ml-iterate/SKILL.md) | A ranked shortlist, including the option to keep the control. |
| Market research and trading | [ml-trading](skills/ml-trading/SKILL.md) | Decision clock, executable control, fees, risk attribution and a rejection rule. |

For a language-model fine-tune, ask for a tokenizer and loss-mask audit, a tiny overfit check and an export test in your serving engine. For a RAG application, measure retrieval recall before changing generation. For an inference optimization, compare latency at a fixed batch size and quality threshold. These workflows use the code and infrastructure in your project.

For an unfamiliar dataset, begin with [investigation and paired probes](benchmarks/system/INVESTIGATION.md). Use [notebook diagrams](benchmarks/campaign/NOTEBOOKS.md) to review preprocessing and validation order. Keep the assessment file closed until the hypothesis, data boundary and metric are frozen.

## Decide whether an ensemble helps

The [metric study](benchmarks/system/METRIC-POLICY.md) covers 12 new datasets and 90 archived Codex choices. For log loss, compare `calibrated` with the unscaled stack. The optional `consensus` rule keeps one fold from accepting a change another vetoes. On the new panel that restriction lost to pooled calibration eight times. F1 tasks need a separate check of the operating point.

Use [the selection workflow](benchmarks/system/DECISION.md) when three CSV pipelines fit the budget and the decision layer matters. Predeclare one of `transfer`, `pooled` or `resampled`. The latter averages over 128 perturbations of development units. Before comparing, verify group or time boundaries, the direction and scale of the metric, and the positive label. For F1 inspect the actual operating point. For ranking inspect pair or query coverage.

`python -m rigorml solve RUN --csv TRAIN.csv --contract CASE.json --strategy resampled` expects a contract with a `task` and optional registered search settings. Start with the task alone. The `neutral` example further below is specific to `run`. Use `python -m rigorml diagnose RUN` after opening the held results. A high score on uncertain units calls for a new independent measurement. None of the policies has demonstrated general dominance over Codex.

With twice the budget on a single-target numerical or mixed table, try [three matched feature changes](benchmarks/system/FEATURES.md) in a separate run. Predeclare `--strategy features` and 24 fits for three folds. Use `diagnose` to distinguish a better individual predictor from a better final blend. Keep the unmodified model as a control.

To test the contribution of an extra member while preserving existing ones, use [greedy stacking](benchmarks/system/STACKING.md). Use `--strategy stack` on three learners or `--strategy feature-stack` for six. Check whether the solution used several models, which metric determined the weights, and whether an isolated decision threshold or calibration test explains a loss.

For class probabilities with `metric` set to `log_loss`, use [`--strategy calibrated`](benchmarks/system/CALIBRATION.md) to isolate the effect of one temperature after voting. In a classification run `python -m rigorml diagnose RUN` also reports correct and incorrect rows’ contributions, confidence bins and high-confidence error counts. It measures the top class separately from an F1 operating threshold.

### Choose a prediction rule

When you have a labeled CSV and a metric, [freeze a task contract](benchmarks/system/DECISION.md#run-on-your-data) and try three predictors on the same splits. The default budget of 12 pipeline fits covers validation and refitting. Use an untouched final test for confirmation.

```bash
python -m rigorml solve .rigorml-runs/test --contract case.json --csv train.csv --strategy resampled
python -m rigorml diagnose .rigorml-runs/test
python -m rigorml solve .rigorml-runs/test --predict incoming.csv --out forecasts.csv
```

The diagnostic checks paired uncertainty and isolates the decision threshold on F1 tasks. In [one of two 16-task studies](benchmarks/system/DECISION.md#c96--average-over-uncertain-decisions), resampling had 11 wins, 2 ties and 3 losses against our earlier rule. Against plain Codex picking from the original grid it went 7/3/6. Both studies leave the broader comparison open. No model API is needed to run these commands.

Choose a research strategy before opening test results. The default stays unchanged.

| Question | Strategy | Fits with three folds | Evidence |
| --- | --- | ---: | --- |
| Can confidence improve at fixed class decisions? | `calibrated` | 12 | [Log loss improved on five of seven text tasks](benchmarks/system/CALIBRATION.md), with two regressions. |
| Does a feature help its own learner? | `features` | 24 | [Ramps helped on 30 of 40 tables](benchmarks/system/FEATURES.md). The full policy tied two seeds on wins, 8 to 8. |
| Do more candidate models help the blend? | `stack` or `feature-stack` | 12 or 24 | [The three-model stack lost to historical Codex menu choices on 19 of 32 tasks](benchmarks/system/STACKING.md). |

For classifiers, `diagnose` separates confidence gains on correct decisions from losses on mistakes. On AG News, log loss improved while the error rate among ≥90% confident predictions rose from 3.2% to 4.8%.

## Your first dataset

Use `python -m rigorml --help` for all commands. Start with the [demo contract](benchmarks/system/workflow-demo.json). For your own CSV, copy the contract to a new file, set the target and feature allowlist, and choose a split appropriate for deployment. For example, save this as `retention.json` for a dataset with repeated customers and binary labels 0 and 1.

```json
{
  "task": {
    "name": "retention",
    "target": "retained",
    "metric": "auc",
    "split": "group",
    "group": "customer_id",
    "features": ["plan", "tenure", "support_requests"],
    "categorical": ["plan"]
  },
  "research": {
    "provider": "local",
    "contest": "retention",
    "description": "Predict retention for unseen customers from activity before renewal."
  },
  "search": {
    "seed": 42,
    "folds": 3,
    "slots": 3,
    "finalists": 2,
    "policy": "neutral",
    "max_fits": 12
  }
}
```

```bash
python -m rigorml run .rigorml-runs/retention --contract retention.json --csv customers.csv
python -m rigorml audit .rigorml-runs/retention
```

Use a distinct directory for a different contract, input file or protection mode. Repeating the same command reuses completed fits. Failed attempts consume the registered fit budget. For predictions on a separate input file, `fit` accepts **only the inner `task` object** as `task.json` and produces a trusted local artifact.

```bash
python -m rigorml fit task.json customers.csv .rigorml-runs/local-model
python -m rigorml predict .rigorml-runs/local-model/model.joblib incoming.csv predictions.csv
```

### What to inspect

| Output of a standard `run` | Question |
| --- | --- |
| `search/research.json` | Which sources and capabilities informed the plan? |
| `search/plan.json` and `search/attempts/` | Which fits were scheduled and how much budget was used? |
| `search/selection.json` | Which single model or blend won on development predictions? |
| `result.json` | Did the selected model beat its control on held rows? Did its exported predictions match? |

The CSV runner supports IID, group and time splits. For ordered data set `time` to the ordering column and `gap` to the number of distinct time units to leave out before the next block. Check label availability separately. Classification metrics include accuracy, ROC AUC, average precision, F1 and log loss. Regression includes RMSE, RMSLE and log RMSE. The [task implementation](ml_system/task.py) defines aggregation, expected labels and allowed target ranges.

### Test a plan on your own data

Keep assessment data separate. For a table of customers with a binary outcome and repeated records per customer, try the [research → EDA → paired tests workflow](benchmarks/system/INVESTIGATION.md).

```bash
python -m rigorml investigate "Predict cancellation for new customers" --csv development.csv --target cancelled --group customer_id --task classification --metric log_loss --k 5 > plan.json
python -m rigorml probe --plan plan.json --csv development.csv --group customer_id --html results.html > results.json
```

The report shows data warnings, sources, controls, gains and losses on two repeats, and hypotheses that need a separate protocol. The [worked example](benchmarks/system/probe-c88-results.json) tested five changes in 36 fits by sharing controls.

### Test a model you already have

Use [paired comparisons](benchmarks/system/PROBABILITIES.md#compare-two-models-from-any-system) with predictions from any framework. When several rows come from the same person, document or recording, use the source as the unit. This example compares two probability files against an independent labeled CSV.

```bash
python -m rigorml brief "multiclass probability calibration" --with-trials --limit 1
python -m rigorml compare --truth held.csv --id row_id --target label --unit source_id \
  --metric log_loss --baseline baseline.csv --candidate candidate.csv
```

The first command brings earlier experiments and failed transfers into the plan. The second reports the paired gain, its interval and the weakest group. For training from scratch, [`classify`](benchmarks/system/PROBABILITIES.md) separates model fitting, probability calibration and selection.

## Choose an adapter

| Input and goal | Entry point | Scope and example |
| --- | --- | --- |
| Labeled CSV | `run RUN --contract SPEC --csv FILE` | [Evaluation and resumption](benchmarks/system/README.md#run-or-resume-from-one-contract) |
| Tabular fitting and scoring new rows | `fit` and `predict` | [Single-task runs](benchmarks/system/README.md#installation-and-single-task-runs) |
| Train, test and submission template | `submission run RUN TRAIN TEST TEMPLATE --contract SPEC` | [Text plus numeric example](benchmarks/campaign/PIZZA.md#run-on-your-own-data). Produces `export/selected.csv`. Upload is a separate action. |
| Class probabilities | `classify fit` and `classify predict` | [Train on numeric or text CSVs with separate calibration and selection rows](benchmarks/system/PROBABILITIES.md#train-and-predict). Use `guard` for an explicit per-example cost limit. |
| Binary F1 from external probabilities | `threshold fit` and `threshold apply` | [Freeze an operating point](benchmarks/system/F1.md) using development folds and check both precision and recall |
| Paired forecasts from any system | `compare --truth FILE --baseline FILE --candidate FILE` | [Grouped or IID comparison](benchmarks/system/PROBABILITIES.md#compare-two-models-from-any-system) for log loss, accuracy, Brier, RMSE and MAE |
| Document retrieval | `run RUN --contract SPEC --retrieval-data DIR` | [Corpus and queries in Parquet, judgments in TSV](benchmarks/system/README.md#run-a-document-retrieval-contract) |
| Binary image classification | `run RUN --contract SPEC --image-data DIR` | [CSV and ZIP inputs](benchmarks/system/README.md#run-binary-image-classification-from-a-sealed-contract). Install `ml_system/requirements-vision.txt`. |
| Daily history | `forecast run RUN --contract SPEC --csv FILE` | [Single-series forecasts](benchmarks/system/ORIGINS.md) with gap plus horizon up to 35 days |
| Panels, hourly data and market events | [Temporal studies](benchmarks/system/TEMPORAL.md) | Dedicated adapters for M4, ETT and quote replay. Offline studies include fees, delays and inventory constraints. |
| Agent or model evaluation | `benchmarks` | [Paired review totals, held-out results, MLE-bench receipts](BENCHMARKS.md) |
| Market forecasts, limits and portfolio rules | [Trading studies](benchmarks/system/TRADING.md) | Blinded forecast evaluation, daily OHLC path bounds and cost-aware spot replays. |

Use `python -m rigorml` before each entry point. For modalities without an adapter, give the agent your own evaluator and use the same skills to design and verify a local experiment. The [campaign directory](benchmarks/campaign/README.md#other-task-adapters) also includes specialized research code for interactive environments, simulation and search.

## Research and iteration

For an open-ended task, start with the agent's own solution. Use [challenge](benchmarks/system/CHALLENGE.md) for a supervised CSV, or preserve the same boundaries with the native evaluator. Inspect the [research notebook](benchmarks/campaign/STUDY.md) for development error slices, mathematical checks, alternatives from other domains and negative controls. Use the decision artifact to serve the selected model or explicitly request the original.

```bash
python -m rigorml study "Forecast demand" --csv dev.csv --time day --target count --metric rmse --html report.html
python -m rigorml study --calls "groupby shift"
python -m rigorml study --contrasts --contest optiver-trading-at-the-close
```

The [short-horizon tools](benchmarks/system/MICROSTUDY.md) separate forecast, quote and action data. Use `microstudy` for aggregate one-unit quote diagnostics or `behavior` on a complete authorized opportunity panel. A new task with a different objective needs its own evaluator.

Compare [ranked approaches](benchmarks/campaign/SOLUTIONS.md) to find a change to isolate. Read the original evidence before adopting an idea. A directory link, a team report and a matched local test support different conclusions.

```bash
python -m rigorml solutions --html solutions.html
python -m rigorml solutions --contest snomed-ct-entity-linking
python -m rigorml solutions --stage ensemble --kind primary --exclude titanic
```

### Inspect a solution and its counterexamples

```bash
python3.12 -m rigorml atlas --out atlas.html
python3.12 -m rigorml notebooks --patterns --method features:tfidf --length 3 --limit 3
python3.12 -m rigorml notebooks --diagram ca61fa1d91f31e37
python3.12 -m rigorml effects DART --limit 2
```

Open `atlas.html` to filter the ranked-author sample and compare two programs or team reports side by side. The [source archive](benchmarks/campaign/NOTEBOOKS.md) has **39,442 programs with traced dependencies** across 464 competition tags. Compare their diagrams and open the exact code sites. The last command surfaces two top-ten teams that both saw better validation with DART and reported opposite leaderboard effects. Code examples, team reports and local tests have separate records.

### Methods and papers

Start with [experiment cards](benchmarks/campaign/IDEA-LOOKUP.md), then look up implementation details and local counterexamples. Interactive briefs include three newer reviews alongside the 81 frozen cards. The portable index keeps the original benchmark snapshot.

```bash
python -m rigorml brief "forecast with trend and seasonality" --source paper
python -m rigorml brief "log loss calibration" --with-trials --json
python -m rigorml brief "document denoising" --with-trials --exclude denoising-dirty-documents
python -m rigorml index search "masked loss for output with partial labels" \
  --available multiple-targets --available partially-observed-targets
python -m rigorml index method training:observed-target-masked-loss
python -m rigorml index pipeline neurips-open-polymer-prediction-2025 3
python -m rigorml evidence "hourly forecasting weekly residual"
python -m rigorml evidence --verify
```

The index searches 3,269 registered contests. The [coverage report](benchmarks/campaign/RESEARCH-INDEX.md#evidence-and-coverage) distinguishes fully reviewed graphs from 2,166 partial source records and raw catalogue entries. A static call can show that a function appears in code. Only a matched experiment can measure its contribution. The [temporal review](benchmarks/campaign/TEMPORAL-REVIEW.md) and 25 local comparison cards add failures and conditions for reuse. The eight latest cover calibration, deterministic refits, guarded probabilities and document templates.

For a blind evaluation, use the [frozen-plan protocol](benchmarks/campaign/README.md#plan-first-analyze-competitors-after-the-freeze) before reading solutions. Use `index search --exclude CONTEST` for source-filtered search. The `brief` command accepts the same repeatable `--exclude` filter. Add `--with-trials` to retrieve measured results alongside the ideas. Review scope and aliases before sharing evidence with a blind solver. Neither a filter nor a new split removes prior knowledge from a model.

For skill development, start with the [paired review cases](benchmarks/kaggle/README.md), then use the [confirmation protocol](benchmarks/kaggle/REFINEMENT.md). The optional [Claude refinement tool](self-refine/README.md) can edit skills and consume model quota. Review changes in a disposable checkout before adopting them. An answer-quality gain still needs an independent prediction benchmark.

## Domain workflows

### Market data

Use `python -m rigorml trading plan "HFT queue" --have book` to see which clocks and events are missing. If the task spans markets, repeat `--track` with `llm`, `spot`, `limits`, `hft`, `binary`, `perpetual` or `onchain`. A declared input remains subject to verification. The planner uses keywords and accepts explicit tracks when names are ambiguous.

For the next step choose the [data format](skills/ml-trading/references/formats.md). The spot and forecast evaluators require aligned prices or outcomes. For books and binary contracts follow the [venue checks](skills/ml-trading/references/markets.md) before choosing an execution model. For model-generated predictions, use [blinded packets](skills/ml-trading/references/forecasts.md). Restrict community reports to leads for negative controls.

### Audit a trading idea

Use `$rigorml:ml-trading` in Codex or `/rigorml:ml-trading` in Claude Code. The [trading skill](skills/ml-trading/SKILL.md) routes a brief to market data checks, a matched control and a way to disprove the idea. It covers HFT, crypto, prediction markets and LLM forecasts. The following commands run offline.

```bash
python3.12 -m rigorml trading plan "LLM crypto volatility" --have daily_closes
python3.12 -m rigorml trading research "queue latency" --limit 3
python3.12 -m rigorml trading research "worldquant" --paired
python3.12 -m rigorml trading verify
python3.12 -m rigorml auto passive-queue benchmarks/system/auto/passive_queue/example.json
```

[Four historical studies](benchmarks/system/TRADING.md) show how conclusions change after checking fills, exposure and other assets. A counterargument prompt beat direct forecasts on 9 of 18 dates. None of six spot rules passed the registered transfer checks. The [160 research cards](skills/ml-trading/references/library.json) separate implementation notes, research, unaudited claims and local results. [Use your own data](skills/ml-trading/references/formats.md).

## Data boundaries

- In `run`, development controls selection. The grader sees held labels after export verification. Keep any additional copies of held data outside training and specify `--hide-held-copy PATH` where needed.
- The standard workflow's `auto` mode selects the macOS sandbox when available. On Linux, request `--isolation linux` to require Bubblewrap and user/network namespaces. `phases` provides process separation with your existing permissions. Linux automatic mode also uses phases. Check the actual mode in the report. Specialized temporal and submission runs have their own stricter prerequisites.
- Keep source data, logs and fitted models private. Only load joblib artifacts that you created or explicitly trust. A checksum detects changes and cannot make untrusted executable content safe.
- Once an outcome influences another model choice, record it as development evidence. Use fresh confirmation cases to support a new claim.

See [contributing](CONTRIBUTING.md) to add a check, adapter or reproducible counterexample.
