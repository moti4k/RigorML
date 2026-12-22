<h1 align="center">
  <img src="assets/research.svg" width="100%" alt="RigorML">
</h1>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="STUDIO.md">Studio</a> ·
  <a href="GUIDE.md">Guide</a> ·
  <a href="BENCHMARKS.md">Results</a> ·
  <a href="https://github.com/moti4k/RigorML/releases/tag/v1.8.0">v1.8.0</a> ·
  <a href="README.ru.md">По-русски</a>
</p>

**Run machine learning experiments with Codex or Claude Code.** Train a baseline, compare changes on the same data and verify the exported predictions. RigorML records which changes helped, which failed and how to repeat each test.

**[Follow an experiment from first fit to audit](RESEARCH.md)** · Preserve an independent model, inspect evidence and compare revisions before opening the final data. [New studies](benchmarks/system/auto/STUDIES.md) cover 30 time series datasets and volatility forecasts on five assets, plus a replay of eight order book files. Open Studies 08–11 in Studio from this checkout.

**[Check what changes the winner](DISCOVERY.md#check-what-changes-the-winner)** · Audit preprocessing, hidden interactions and [different forecasts from identical training fits](benchmarks/system/auto/regimes/README.md).

**Choose the next experiment.** [Search across competitions and code](SCOUT.md), give the solver an independent attempt, and check a stream of fresh comparisons without repeatedly tuning on the same holdout.

**Resume an experiment** with a [versioned project plan](PROGRESS.md) in Studio. [Scientific checks](SCIENCE.md) can disprove a proposed invariance or test extra signal against your own forecasts. See the [three-session pilot](benchmarks/system/auto/forward/README.md) and [16-task comparison](benchmarks/system/auto/MATH.md), including regressions. These additions are in the current checkout.

**Use your own models.** [Start with an open research brief](OPEN.md), bring independent predictions and test a discovery rule. [Compare six selection policies](benchmarks/system/auto/OPEN.md) on 16 datasets, or open study 07 in Studio from the checkout. The [remote worker](STUDIO.md#remote-handoff) supports resumable collection over an existing SSH connection.

**Would more data help?** [Review missing sources](SOURCES.md) and [test a delay](benchmarks/system/auto/acquisition/README.md). In a rental demand study, rescaling the last known deviation reduced later RMSE by 9.38%. Weather gains varied by period.

**Before spending another training run**, see [when history changed a model choice](benchmarks/system/auto/history/README.md), [compare an ensemble against FLAML on 20 tables](benchmarks/system/auto/compute/README.md) or [resume a checkpointed trainer](STUDIO.md#checkpointed-training). For market research, [compare trade volume with displayed depth](benchmarks/system/auto/passive/README.md).

[Check ensemble contributions](OPEN.md#does-a-weak-model-help-the-mixture) · [Compare benchmark results and limits](benchmarks/system/auto/PANELS.md)

[Compare two machines](OPEN.md#compare-two-machines) · [Audit project evidence](PROGRESS.md#audit-evidence-before-delivery)

## Explore the reports

Open a downloaded HTML file in your browser. No installation or account required.

| Download | What you can check |
| --- | --- |
| [Studio](https://github.com/moti4k/RigorML/releases/download/v1.8.0/RigorML-Studio.html) | Explore a recorded queue, learning curves and comparable runs |
| [Prediction errors](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-diagnostics.html) | Why a model misses demand in a simulated store |
| [Feature selection](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) | Which of three rules helped on 62 public datasets |
| [Model comparison](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html) | Which changes beat the starting model in four studies |
| [Competition solutions](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-competition-solutions.html) | How teams approached 626 competitions |

[Follow one forecast from an independent attempt to four new datasets](benchmarks/system/auto/blind_series/README.md). See the original method, the gap to Theta and a change that helped yearly demand but hurt quarterly demand.

## Quickstart

### Add RigorML to your agent

**Codex desktop** · Open the folder you want to work in. Paste one of these prompts into the chat. The first run may require network or installation approval.

**Existing project**

> Connect https://github.com/moti4k/RigorML to this project only. Follow .codex/INSTALL.md. Use a separate environment. Inspect my training code and data, reproduce the baseline, and test one improvement on the same split. Ask if the target or metric is unclear. Keep my files intact and show the verified report.

**[Choose the next full experiment](benchmarks/system/auto/shortlist/README.md)** · Compare individual pilots, complementary predictions and sensitivity to a single block. See when the shortlist missed a strong idea and when the final choice went wrong across 12 initial and 8 additional tasks.

**[Choose the team and reasoning effort](TEAM.md)** · Preview a decision with one solver or independent proposals and a critic. Set one token allowance for the discussion and a separate deadline for training.

**Midway through a task?** [Resume from this chat](CONTINUE.md) after setup.

> Use RigorML to pick up our work here. Check my changes, runs and failed ideas. Verify the best comparable result, research what we missed and run the next useful experiment. Leave the working version intact.

**Empty folder**

> Set up https://github.com/moti4k/RigorML in this folder following .codex/INSTALL.md. Run its offline handwritten digits example on CPU. Verify the result and open the report. Tell me how to use my own data next.

**Follow a run** · The linked Codex runner connects to one [live Studio per project](STUDIO.md#project-sessions). Codex opens it beside the chat when the browser is available or shares its local link. See analyses, the current plan and training results in one place. The [held comparison](STUDIO.md#read-a-decision) also works without a browser. [Track delayed outcomes](STUDIO.md#follow-scheduled-predictions) to see whether enough observations can still be scored.

**Manual setup** · Link the nine skills to an existing project. Keep the checkout in place.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
cd rigorml
python3.12 -m rigorml codex --project /path/to/your-project
```

In a new chat for this project, look for **RigorML** or `using-rigorml` in the skill picker. You can also ask Codex to read `.agents/skills/using-rigorml/SKILL.md` directly. [Global install and removal](.codex/INSTALL.md)

**Claude Code** · Run these commands in a Claude Code session.

```text
/plugin marketplace add moti4k/RigorML
/plugin install rigorml@rigorml
/reload-plugins
```

Start with `/rigorml:ml-plan`. [Other editors](GUIDE.md#agent-integrations) · [Upgrade an installation](GUIDE.md#upgrading-an-existing-installation)

**Try this prompt with your own data**

> Predict cancellations next month. We have several rows per customer and a budget of 12 fits. Show which features are available at prediction time. Hold out the last observed month, compare two changes to the baseline and check that the exported predictions match.

### Run a real experiment

From the repository root, set up Python 3.12 and run the CPU demo. It uses data bundled with scikit-learn and needs no API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m rigorml doctor
python -m rigorml demo .rigorml-runs/demo
python -m rigorml audit .rigorml-runs/demo/run
```

Open `.rigorml-runs/demo/run/result.json`. In our run both models scored 53.2042 RMSE on the same 111 held-out rows. Both exports reproduced their predictions exactly.

[Use your CSV](GUIDE.md#your-first-dataset) · [Choose an adapter](GUIDE.md#choose-an-adapter) · [Protect the test set](GUIDE.md#data-boundaries)

### Run your own project

Start with a [task card](examples/research/digits.json). This example classifies 1,797 handwritten digit images bundled with scikit-learn. The split holds out images. Writer identities are unavailable. RigorML freezes forecasts and verifies them before scoring. The local report includes follow-up methods and a primary paper when available.

```bash
python examples/research/digits.py .rigorml-runs/digits.csv
python -m rigorml auto run .rigorml-runs/first .rigorml-runs/digits.csv examples/research/digits.json
```

Open `.rigorml-runs/first/report.md`. [Seven supported domains and the data checklist](AUTO.md) · [Measured results and limitations](benchmarks/system/auto/README.md) · [Evidence counts](benchmarks/system/auto/coverage.json)

**[Leave one task running](UNATTENDED.md)** on Linux or macOS, with an [experimental Windows path](UNATTENDED.md#windows-preview). Set a deadline, preserve a baseline, test alternatives and return to a verified report. Public literature and repository lookup is optional.

## Plan a long search

Give the agent a deadline, available machines and the smallest gain worth pursuing. [Allocate a campaign](ALLOCATION.md) to protect the release window, reserve a new idea and choose the next fit. [Two studies on 28 additional tables](benchmarks/system/auto/allocation/README.md) kept historical priority experimental.

[Track a forecast hypothesis](DISCOVERY.md#follow-a-hypothesis-into-the-next-window) from its first prediction to later errors. A [seven-dataset study](benchmarks/system/auto/interactions/README.md) shows why even a correction that improved 100 of 108 source series stayed optional.

[Working for days or weeks](UNATTENDED.md#long-studies) · Protect time for original models and a final check. In a [digits study](benchmarks/system/auto/long_search/README.md), a change of estimator helped after extra trials stalled.

[Give the solver one open question](DISCOVERY.md) with `auto brief --focus`. Compare [one hour, six hours and a day](ALLOCATION.md#protect-the-first-meaningful-result) before starting a slow branch. On [six regression tasks](benchmarks/system/auto/synthesis/README.md), selecting a correction when supported by validation worked better on average than always using the deepest formula.

[Estimate which pilot to continue](HORIZON.md) and review that forecast after training. On [35 OpenML datasets](benchmarks/system/auto/horizon/lcbench/README.md), adding history helped against a frozen archive. A validation leader remained a strong control.

[Decide how long to train before cutting a branch](FIDELITY.md). On [19 time-series classification tasks](benchmarks/system/auto/fidelity/README.md), keeping two of eight recipes after 256 updates missed the eventual 1,024-step development winner in 12 of 38 runs.

[Test how much history a forecast needs](TIMECHECK.md). On four archived series, short-context screening missed three later winners. Only one miss cost more than 0.1% of the best later RMSE. [See the controls and a separate fifth replication](benchmarks/system/auto/timecheck/README.md).

## Watch an experiment

[See why a market study chose no action](benchmarks/system/auto/move_gate/README.md). Studio separates selection evidence from the later cost checks. [Choose the rules or add a Python forecast](AUTO.md#choose-which-hypotheses-to-run).

**Choose the search depth.** [Fast, Card and Quality](AUTO.md#choose-the-search-depth) share the same evaluation split. Add `--hold` when enqueuing to pick a mode in Studio before starting. On [27 development tasks](benchmarks/system/auto/effort/README.md), Quality used 2.76× the CPU time of Card at eight slots. It won on six tasks, tied on 17 and lost on four. On a [second set of 12 tables](benchmarks/system/auto/effort/README.md#transfer-to-twelve-other-tables) with 11 slots, it won on eight and tied on four.

[Studio](STUDIO.md) shows the current fit, its learning curves and memory use, and which job can start next. Open **Compare** to see how much quality each extra second bought on matching data splits. Start from the environment above.

```bash
python -m pip install -r ml_system/studio/requirements.txt
python -m rigorml studio enqueue .rigorml-runs/digits.csv examples/research/digits.json --auto --name "Digits"
python -m rigorml studio serve --work
```

Open `http://127.0.0.1:8765/`. Run the image export above first. The worker trains on handwritten digits. Select **Live** to explore 16 recorded jobs. **Recorded** returns to the local queue. [Read the curves, project plan and reports](STUDIO.md#read-the-workspace). To monitor an existing queue without starting work, use `python -m rigorml studio`.

[Use a training script](STUDIO.md#follow-your-own-trainer) · [Browse methods](STUDIO.md#research-methods) · [Results on 18 datasets and two market weeks](benchmarks/system/studio/README.md)

[Open the offline Studio 1.8 example](https://github.com/moti4k/RigorML/releases/download/v1.8.0/RigorML-Studio.html) · Recorded data, no Python required

<details><summary>Preview Studio</summary>

![Studio shows a recorded training curve with its validation minimum, host usage and queued jobs](benchmarks/system/studio/desktop.png)

In the recording, choose **Defects · adaptive** below the chart. Open **Details** to inspect the folds, compare matched runs or follow a proposed check to the method library.

</details>

[Work with data larger than RAM](PARTITIONS.md). Scan arrival times in batches, join unordered events to prediction times and resume interrupted work one partition at a time. [Measure the effect of delay](PARTITIONS.md#which-part-of-the-delay-costs-accuracy) on a saved forecast, separating changes in entry, exit and quote coverage.

[Choose a batch size](STUDIO.md#choose-a-batch-for-a-custom-trainer) with a short CPU pilot. Compare training time, memory and validation quality before switching.

## Find out why a model fails

In the simulated demand example, the effect of a discount depends on traffic. The simulator makes this interaction deliberately strong. On 480 held-out rows the baseline scored 9.33 RMSE. Adding both features separately gave 9.32. Modeling their interaction brought RMSE down to **3.52**.

```bash
python -m rigorml eda demo .rigorml-runs/eda
python -m rigorml eda verify .rigorml-runs/eda
```

Open `.rigorml-runs/eda/report.html`. Use **Error groups** to find repeated failures and **Comparisons** to check simpler explanations. [Use your own predictions](benchmarks/system/DEEP-EDA.md#bring-your-model)

[![Demand prediction errors on simulated data](assets/deep-eda.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-diagnostics.html)

**Does this transfer?** On 62 public datasets, the default feature selection rule improved on a fixed linear model in 25 cases, tied in 35 and lost in two. The median gain was zero. [Inspect every result](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) · [Study design](benchmarks/system/DEEP-EDA.md#what-changed-on-62-datasets)

## Compare models

For research teams, [audit solo and specialist budgets](benchmarks/system/auto/roles/README.md) before comparing scores. The offline meter counts resumed context, separate sessions, failed evaluations and CPU time.

[Lab Arena](benchmarks/system/ARENA.md) trains several starting models, tries changes and locks its choice before scoring. The [task card](examples/arena/card.json) sets the target, available features, metric and budget.

```bash
python examples/arena/make.py .rigorml-runs/batches
python -m rigorml lab arena run .rigorml-runs/batches/run .rigorml-runs/batches/train.csv examples/arena/card.json
```

Open `.rigorml-runs/batches/run/report.html`. The [selection report](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-selection.html) shows the chosen model, its backup and predictions. [Agent workflow](examples/arena/workflow.json) · [Predict on new rows](benchmarks/system/ARENA.md#run-one-job)

| Local comparison | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| Guarded search vs best starting model | 6 | 24 | 0 |
| Arena vs independently written Codex programs | 2 | 0 | 4 |
| One specialist trial vs original schedule | 6 | 6 | 0 |

Each row covers different tasks. A tie means the loss change stayed within ±0.5 points. The independently written programs had different compute budgets. [Methods, individual splits and limitations](benchmarks/system/arena16/README.md)

## Choose what to test next

Save an independent idea before reading other solutions. Review the evidence, then rank your own proposals alongside methods from similar tasks.

```bash
python -m rigorml ideas fresh "Forecast weekly store demand" --json
python -m rigorml ideas evidence "Forecast weekly store demand" --limit 4
python -m rigorml ideas rank "Forecast weekly store demand" --limit 4
```

The local index covers **7,966 records across 878 method labels**. A clear gain moves a method up, a loss moves it down and uncertain comparisons leave its score unchanged. More search can still make a particular prediction worse.

[Record feedback](benchmarks/system/IDEAS.md#learn-from-a-comparison) · [Compare idea sources](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-experiment-selection.html) · [Compare trial budgets](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-trial-budget.html)

## Choose a workflow

| If you need to… | Start here |
|---|---|
| Turn an ambiguous request into an experiment | [Research and data sourcing](skills/ml-research/references/fieldwork.md) · [Plan](skills/ml-plan/SKILL.md) |
| Improve a working model | [Preserve the control](benchmarks/system/CHALLENGE.md) · [Compare independent ideas](benchmarks/system/LAB.md) |
| Classify rows or complete signals | [Resume a search](benchmarks/system/LOOPS.md#use-it-on-your-own-data) · [Learn from 100 tasks](benchmarks/system/REPAIR.md) |
| Forecast over time | [Rolling evaluation](benchmarks/system/ORIGINS.md) · [Time and panel models](benchmarks/system/TEMPORAL.md) |
| Work with text, images or retrieval | [Classification](benchmarks/system/PROBABILITIES.md) · [Images](benchmarks/system/README.md#run-binary-image-classification-from-a-sealed-contract) · [Retrieval](benchmarks/system/README.md#run-a-document-retrieval-contract) |
| Forecast relative performance | [Try rank probabilities](benchmarks/system/auto/m6/README.md) · [Check funding and contract exits](benchmarks/system/auto/expiry/README.md) |
| Investigate execution and market data | [Queue and latency checks](benchmarks/system/LOOPS.md#execution) · [Historical costs](benchmarks/system/CROSSING.md) |
| Revisit an earlier attempt | [Compare a sealed answer to expert solutions](benchmarks/system/REFLECT.md) · [Audit a policy update](benchmarks/system/LOOPS.md#learning-across-tasks) |

For a custom architecture, generative model or unsupported data format, bring your own trainer and evaluator. Use the same skills to define the split, budget, controls and serving checks.

## Test independent ideas

[RigorML Lab](benchmarks/system/LAB.md) gives one branch the development data and a second branch relevant methods and previous failures. It tests each distinct registered idea and directs remaining trials using development results. Keep outside material away from a blind evaluation.

```bash
python -m rigorml research start "forecast demand under distribution shift" .rigorml-runs/sources --domain series --data thin
python -m rigorml brief "Generalize to machines never seen in training" --semantic --with-code
```

`research start` prepares a local review plan. The agent reads sources with its permitted tools and records findings, counterexamples and gaps. If a dataset is missing, use `--data missing` to explore public archives, collection and licensed samples. [Research protocol](skills/ml-research/references/fieldwork.md)

## Keep the first solution

Save the first working predictor before opening external solutions. Give it the same test as any new approach. For numeric binary classification on independent rows you can extend a search without losing earlier choices.

```bash
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 4
python -m rigorml progress study
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 16 --predict query.csv
```

Check `progress` before extending. It flags repeated predictions and shows when different feature limits would retry the same recipe. The query file contains the same ordered features without the target. For repeated entities or forecasting, use the [group or time split guide](GUIDE.md#choose-an-adapter).

## Solution explorer

Search **3,501 sources from 627 contests** with Python and the standard library. Select a contest, compare teams and trace a difference to a testable idea. No account is required.

```bash
python3.12 -m rigorml solutions --html solutions.html
python3.12 -m rigorml solutions --contest kelp-wanted
```

[![Solution explorer comparing teams in satellite image segmentation](assets/explorer.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-competition-solutions.html)

**[Explore the research map](benchmarks/system/auto/connections/README.md)** · Run `python -m rigorml auto graph --html map.html` to trace a question to papers, the exact steps in two ranked solutions, code locations and measured failures. Switch the control to see when a gain disappears.

The [catalog](benchmarks/campaign/SOLUTIONS.md) includes 36 organizer summaries, 2,661 ranked Kaggle writeups and 804 community links. The [code index](benchmarks/campaign/NOTEBOOKS.md) covers 85,295 programs and 39,614 code graphs. These collections overlap. Mentioning a technique can mean that it failed. Read the original passage and compare a matched control before transferring a claim.

[Ten archived tasks and the Wunder review](benchmarks/system/auto/retrospective/README.md) show how we compare independent plans with ranked solutions. In a [four-task transfer test](benchmarks/system/auto/focus/README.md), selecting higher-risk rows for the final model hurt probability accuracy on all four datasets.

[Explore 31,233 paper leads across 136 volumes](benchmarks/system/auto/literature_growth/README.md) · [Search beyond the index](benchmarks/system/auto/frontier/README.md) · [Learn from model errors](benchmarks/system/auto/directions/README.md)

[58 paper reviews](benchmarks/system/PAPERS.md) · [Search by meaning](benchmarks/system/SEMANTIC.md) · [MLE-bench pilot results](BENCHMARKS.md#mle-bench) · [Run the checks](CONTRIBUTING.md#verify-locally)

## Agent skills

<details>
<summary>All nine skills and when to use them</summary>

<!-- BEGIN_SKILLS_TABLE -->
| Skill | Description |
|-------|-------------|
| [ml-competition](skills/ml-competition/SKILL.md) | Analyze a competition solution, audit its evidence, and turn promising techniques into controlled ML experiments. |
| [ml-debug](skills/ml-debug/SKILL.md) | Diagnose ML failures, regressions, and silent data or configuration errors using discriminating checks. |
| [ml-experiment](skills/ml-experiment/SKILL.md) | Register a controlled ML comparison, record successes and failures, and carry scoped lessons into later experiments. |
| [ml-iterate](skills/ml-iterate/SKILL.md) | Rank the next ML experiments from prior results, uncertainty, and deployment constraints. |
| [ml-plan](skills/ml-plan/SKILL.md) | Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits. |
| [ml-research](skills/ml-research/SKILL.md) | Investigate ML decisions and related questions across disciplines using primary sources, rival explanations and reproducible tests. |
| [ml-trading](skills/ml-trading/SKILL.md) | Research and test trading signals, forecast probabilities, portfolio rules and execution in HFT, crypto, prediction markets and other financial markets. Use for an offline backtest, signal audit or paper ledger. |
| [ml-verify](skills/ml-verify/SKILL.md) | Verify ML code, loss math, configurations, evaluation, and inference before expensive runs. |
| [using-rigorml](skills/using-rigorml/SKILL.md) | Start or resume ML research with a native evaluator, matched experiments and a verifiable handoff. |
<!-- END_SKILLS_TABLE -->

</details>

## Contribute

A failed transfer is useful. Include the data boundary, the matched control, the proposed change and both scores. [Contribution guide](CONTRIBUTING.md) · [Experiment journal](experiments/journal.md) · [License](LICENSE) · [Source history](SOURCE_SNAPSHOT.json)
