<p align="center">
  <img src="assets/header.svg" width="100%" alt="SuperML — ML engineering for Codex and Claude Code">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="GUIDE.md">Field guide</a> ·
  <a href="BENCHMARKS.md">Benchmarks</a> ·
  <a href="benchmarks/campaign/RESEARCH-INDEX.md">Research index</a> ·
  <a href="benchmarks/system/TRADING.md">Trading</a> ·
  <a href="README.ru.md">По-русски</a>
</p>

# SuperML

**An ML/AI engineering harness for Codex and Claude Code.** Give your agent a task, data boundaries and a compute budget. SuperML helps it find a defensible baseline, test a hypothesis, check for leakage and show whether the exported model still works on unseen data.

Use the **nine agent skills** with your own stack, from forecasting and computer vision to retrieval, fine-tuning and inference. For supported tasks, the **Python runner** also trains models, records fit attempts, freezes selection and checks exported predictions before scoring.

> **Example request**
> “Predict demand 28 days ahead. Promotion data arrives late. Check what we know on each forecast date, compare two approaches with a seasonal baseline, and show me the weeks where the winner loses.”

## Quickstart

### Add SuperML to your agent

**Codex** · Link the skills to one project. Substitute the absolute path of your project. Keep the checkout in place.

```bash
git clone https://github.com/moti4k/superml.git
cd superml
python3.12 -m superml codex --project /path/to/your-project
```

Open the project in Codex and start with `$superml:using-superml` or `$superml:ml-verify`. [Global install and removal](.codex/INSTALL.md)

**Claude Code** · Run these commands in the Claude Code session.

```text
/plugin marketplace add moti4k/superml
/plugin install superml@superml
/reload-plugins
```

Try `/superml:ml-plan` with your task description. For a local checkout, start `claude --plugin-dir /absolute/path/to/superml`. [Local setup and other editors](GUIDE.md#agent-integrations)

### Try it without an agent

Run from the checkout. The brief command works with Python 3.12 and the standard library. No API key, account or dataset download is required.

```bash
python3.12 -m superml brief "Forecast store demand from recent sales history" \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 1
```

| Result | Reason | What to try |
| --- | --- | --- |
| Ready | Historical sales are available | Compare lagged and rolling features with the same model without them. |
| Check first | Product hierarchy is unspecified | Confirm membership before reconciling aggregate forecasts. |
| Blocked | Future schedules are unavailable | Keep future promotion values out of the model. |

Each proposal includes its control, scope and links to the original evidence. Use `--source paper` to restrict the search to research papers or `--json` to feed another tool.

### Audit a trading idea

Use `$superml:ml-trading` in Codex or `/superml:ml-trading` in Claude Code. The [trading skill](skills/ml-trading/SKILL.md) routes a brief to market data checks, a matched control and a way to disprove the idea. It covers HFT, crypto, prediction markets and LLM forecasts. The following commands run offline.

```bash
python3.12 -m superml trading plan "LLM crypto volatility" --have daily_closes
python3.12 -m superml trading research "queue latency" --limit 3
python3.12 -m superml trading verify
```

[Four historical studies](benchmarks/system/TRADING.md) show how conclusions change after checking fills, exposure and other assets. A counterargument prompt beat direct forecasts on 9 of 18 dates. None of six spot rules passed the registered transfer checks. The [110 research cards](skills/ml-trading/references/library.json) separate implementation notes, research, unaudited claims and local results. [Use your own data](skills/ml-trading/references/formats.md).

### Inspect a solution and its counterexamples

```bash
python3.12 -m superml atlas --out atlas.html
python3.12 -m superml notebooks --patterns --method features:tfidf --length 3 --limit 3
python3.12 -m superml notebooks --diagram ca61fa1d91f31e37
python3.12 -m superml effects DART --limit 2
```

Open `atlas.html` to filter the ranked-author sample and compare two programs or team reports side by side. The [source archive](benchmarks/campaign/NOTEBOOKS.md) has **39,442 programs with traced dependencies** across 464 competition tags. Compare their diagrams and open the exact code sites. The last command surfaces two top-ten teams that both saw better validation with DART and reported opposite leaderboard effects. Code examples, team reports and local tests have separate records.

### Run a real experiment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m superml doctor
python -m superml demo .superml-runs/demo
python -m superml audit .superml-runs/demo/run
```

This CPU example uses an included scikit-learn dataset. In our run, the selected model **tied the control at 53.2042 RMSE** on 111 held rows. Both exported models reproduced their predictions exactly. Repeat the demo to verify the result without repeating its eight fits. Open `.superml-runs/demo/run/result.json` for the score, paired interval, timing and isolation mode.

[Use your own CSV](GUIDE.md#your-first-dataset) · [Task contracts](GUIDE.md#choose-an-adapter) · [Isolation and trusted models](GUIDE.md#data-boundaries)

### Choose a prediction rule

When you have a labeled CSV and a metric, [freeze a task contract](benchmarks/system/DECISION.md#run-on-your-data) and try three predictors on the same splits. The default budget of 12 pipeline fits covers validation and refitting. Use an untouched final test for confirmation.

```bash
python -m superml solve .superml-runs/test --contract case.json --csv train.csv --strategy resampled
python -m superml diagnose .superml-runs/test
python -m superml solve .superml-runs/test --predict incoming.csv --out forecasts.csv
```

The diagnostic checks paired uncertainty and isolates the decision threshold on F1 tasks. In [one of two 16-task studies](benchmarks/system/DECISION.md#c96--average-over-uncertain-decisions), resampling had 11 wins, 2 ties and 3 losses against our earlier rule. Against plain Codex picking from the original grid it went 7/3/6. Both studies leave the broader comparison open. No model API is needed to run these commands.

Choose a research strategy before opening test results. The default stays unchanged.

| Question | Strategy | Fits with three folds | Evidence |
| --- | --- | ---: | --- |
| Can confidence improve at fixed class decisions? | `calibrated` | 12 | [Log loss improved on five of seven text tasks](benchmarks/system/CALIBRATION.md), with two regressions. |
| Does a feature help its own learner? | `features` | 24 | [Ramps helped on 30 of 40 tables](benchmarks/system/FEATURES.md). The full policy tied two seeds on wins, 8 to 8. |
| Do more candidate models help the blend? | `stack` or `feature-stack` | 12 or 24 | [The three-model stack lost to historical Codex menu choices on 19 of 32 tasks](benchmarks/system/STACKING.md). |

For classifiers, `diagnose` separates confidence gains on correct decisions from losses on mistakes. On AG News, log loss improved while the error rate among ≥90% confident predictions rose from 3.2% to 4.8%.

### Test a plan on your own data

Keep assessment data separate. For a table of customers with a binary outcome and repeated records per customer, try the [research → EDA → paired tests workflow](benchmarks/system/INVESTIGATION.md).

```bash
python -m superml investigate "Predict cancellation for new customers"   --csv development.csv --target cancelled --group customer_id   --task classification --metric log_loss --k 5 > plan.json
python -m superml probe --plan plan.json --csv development.csv   --group customer_id --html results.html > results.json
```

The report shows data warnings, sources, controls, gains and losses on two repeats, and hypotheses that need a separate protocol. The [worked example](benchmarks/system/probe-c88-results.json) tested five changes in 36 fits by sharing controls.

### Test a model you already have

Use [paired comparisons](benchmarks/system/PROBABILITIES.md#compare-two-models-from-any-system) with predictions from any framework. When several rows come from the same person, document or recording, use the source as the unit. This example compares two probability files against an independent labeled CSV.

```bash
python -m superml brief "multiclass probability calibration" --with-trials --limit 1
python -m superml compare --truth held.csv --id row_id --target label --unit source_id \
  --metric log_loss --baseline baseline.csv --candidate candidate.csv
```

The first command brings earlier experiments and failed transfers into the plan. The second reports the paired gain, its interval and the weakest group. For training from scratch, [`classify`](benchmarks/system/PROBABILITIES.md) separates model fitting, probability calibration and selection.

## What changes with SuperML?

| Evaluation | Reference | With SuperML | What was measured |
| --- | ---: | ---: | --- |
| [Codex](BENCHMARKS.md#agent-reviews) | 21/24 | **23/24** | Three paired solution reviews, one blind reviewer |
| [Claude Code](BENCHMARKS.md#agent-reviews) | 282/510 | **450/510** | Historical snapshot, 34 ML and agent prompts, model judges |
| [Linear model](BENCHMARKS.md#model-search) | 1 win | **13 wins** | Seven datasets, two seeds, same held rows |
| [FLAML](BENCHMARKS.md#model-search) | 5 wins | 5 wins | Ten shared comparisons, different search limits |

The first two rows measure response quality. The last two measure trained models. A separate [sensitivity check](benchmarks/system/SKILL-CHOICE.md) found that changing option order erased an early gain. The default search keeps a neutral recipe order.

**Does more context improve predictions?** On [ten classification tasks](benchmarks/system/INVESTIGATION.md#what-changes-when-codex-sees-more-evidence), adding development diagnostics to a fixed Codex selection menu yielded 82.87% mean held accuracy versus 82.89% with the plain prompt. Nine tasks tied and one lost. We kept the existing default.

**MLE-bench v1** · Seven of 75 tasks have local pilot results. Four cleared a reference medal threshold on all three seeds. SuperML has **no official agent rank**. On the [seventh task](benchmarks/campaign/DOCUMENTS.md), all 29 test pages shared originals with training. The model also improved RMSE from 0.05366 to 0.02660 when each original was held out in turn. [Scores, reference positions and seven other systems](BENCHMARKS.md#mle-bench).

**Class probabilities** · On six additional test panels, averaging selected forecasts lowered log loss against logistic regression five times and tied once. A separate cap on per-example risk increased average loss in five panels. [Results and controls](benchmarks/system/PROBABILITIES.md#six-further-tests)

## Explore the system

| Start here | What you get |
| --- | --- |
| [Research index](benchmarks/campaign/RESEARCH-INDEX.md) | 507 method guides and 146 reviewed ranked solutions across 40 evaluation scopes. [Interactive briefs](benchmarks/campaign/IDEA-LOOKUP.md) cover 84 hypotheses and 48 paper analyses. |
| [Competition analysis](benchmarks/campaign/README.md) | Freeze a plan before opening solutions. Inspect dependencies in [OTTO](benchmarks/campaign/OTTO-RANKED-GRAPHS.md), [Optiver](benchmarks/campaign/OPTIVER-SOLUTION-GRAPHS.md) and [ECG](benchmarks/campaign/ECG-RANKED-GRAPHS.md). |
| [Prediction comparisons](benchmarks/system/PROBABILITIES.md) | Evaluate external models, inspect the weakest groups, train calibrated classifiers and test a per-class probability floor. |
| [Training and export](benchmarks/system/README.md) | Grouped, temporal or IID validation, fit limits, fold-local preprocessing, model selection, ensembles and held-out grading. |
| [Forecasts and market research](benchmarks/system/TEMPORAL.md) | Rolling origins, multi-series tests, latency and cost checks. Lower forecast error can still leave no profitable trade. |
| [Competition files](benchmarks/campaign/PIZZA.md) | Refit on allowed rows, validate test IDs and reproduce a local submission file. |
| [Improving the skills](benchmarks/kaggle/README.md#refine-the-competition-skill) | Compare answers on blinded cases, reject regressions and keep confirmation cases separate. |

## Agent skills

<!-- BEGIN_SKILLS_TABLE -->
| Skill | Description |
|-------|-------------|
| [ml-competition](skills/ml-competition/SKILL.md) | Analyze a competition solution, audit its evidence, and turn promising techniques into controlled ML experiments. |
| [ml-debug](skills/ml-debug/SKILL.md) | Diagnose ML failures, regressions, and silent data or configuration errors using discriminating checks. |
| [ml-experiment](skills/ml-experiment/SKILL.md) | Use when starting, logging, or reviewing ML experiments — maintains a persistent experiment journal with hypotheses, results, and learnings across sessions |
| [ml-iterate](skills/ml-iterate/SKILL.md) | Rank the next ML experiments from prior results, uncertainty, and deployment constraints. |
| [ml-plan](skills/ml-plan/SKILL.md) | Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits. |
| [ml-research](skills/ml-research/SKILL.md) | Research ML techniques and compare approaches using primary sources and project evidence. |
| [ml-trading](skills/ml-trading/SKILL.md) | Research and test trading signals, LLM forecasts, portfolio rules and execution in HFT, crypto, prediction markets and other financial markets. Use for an offline backtest, signal audit or paper ledger. |
| [ml-verify](skills/ml-verify/SKILL.md) | Verify ML code, loss math, configurations, evaluation, and inference before expensive runs. |
| [using-superml](skills/using-superml/SKILL.md) | Route ML research, planning, verification, debugging, iteration, trading studies and experiment logging to the appropriate SuperML skill. |
<!-- END_SKILLS_TABLE -->

## Contribute

A useful contribution can start with one failed experiment. Include the task, the competing approaches, what was known at prediction time and the result on the same held rows. [Contribution guide](CONTRIBUTING.md) · [Experiment journal](experiments/journal.md) · [License](LICENSE) · [Source history](SOURCE_SNAPSHOT.json)
