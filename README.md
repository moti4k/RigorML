<p align="center">
  <img src="assets/research.svg" width="100%" alt="RigorML · ML research and experimentation for Codex and Claude Code">
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="GUIDE.md">Field guide</a> &nbsp; · &nbsp;
  <a href="#solution-explorer">Solution explorer</a> &nbsp; · &nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp; · &nbsp;
  <a href="README.ru.md">По-русски</a>
</p>

# RigorML

**Give your coding agent a way to test its ML ideas.** RigorML is an experiment harness for Codex and Claude Code. It combines nine agent skills, a searchable library of solutions and local Python tools for training, comparison and verification.

> “Predict cancellations next month. We have several rows per customer and a budget of 12 fits. Find where the current model fails, try one original idea and one from a related problem, then check the exported predictions.”

The first step is to reconstruct what was known at each prediction date. The agent can then reserve future customers or periods, save the original model and compare alternatives on the same examples. The result includes a decision, the evidence behind it and a way to rerun it.

**[Release 1.6](https://github.com/moti4k/RigorML/releases/tag/v1.6.0)** &nbsp;·&nbsp; [Lab Arena](benchmarks/system/ARENA.md) &nbsp;·&nbsp; [Interactive results](https://github.com/moti4k/RigorML/releases/download/v1.6.0/SuperML-1.6-Arena.html) &nbsp;·&nbsp; [Agent workflow](examples/arena/workflow.json)

## Quickstart

Upgrading from SuperML? Keep the existing checkout. `python -m superml` still works. [Update linked skills and plugins](GUIDE.md#upgrading-from-superml).

### Add RigorML to your agent

**Codex** · Link the skills to an existing project. Keep the checkout in place.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
cd rigorml
python3.12 -m rigorml codex --project /path/to/your-project
```

Open the target project and select `$rigorml:using-rigorml` or `$using-rigorml` from the skills menu. Try the prompt above. [Install for all projects or remove the links](.codex/INSTALL.md)

**Claude Code** · Run these commands in a Claude Code session.

```text
/plugin marketplace add moti4k/RigorML
/plugin install rigorml@rigorml
/reload-plugins
```

Start with `/rigorml:ml-plan`. For the Python tools, run commands from a checkout. [Other editors and setup](GUIDE.md#agent-integrations)

### Run a real experiment

This CPU example uses an included scikit-learn dataset. After dependency installation the demo runs locally without an API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m rigorml doctor
python -m rigorml demo .rigorml-runs/demo
python -m rigorml audit .rigorml-runs/demo/run
```

Open `.rigorml-runs/demo/run/result.json`. Our two exports reproduced the predictions on 111 held examples. Both models scored 53.2042 RMSE. Run the same command again to verify the result without repeating its eight fits.

[Bring your own CSV](GUIDE.md#your-first-dataset) · [Choose an adapter](GUIDE.md#choose-an-adapter) · [Data boundaries](GUIDE.md#data-boundaries)

## Compare models before spending another fit

[Lab Arena](benchmarks/system/ARENA.md) trains a strong portfolio, tests changes from model errors, source material and an independent analogy, then verifies a frozen output and its backup. It supports tables, short text, complete waveforms, small raster images, one-step forecasts and ranked slates. The default runs offline.

```bash
python examples/arena/make.py .rigorml-runs/batches
python -m rigorml lab arena run .rigorml-runs/batches/run .rigorml-runs/batches/train.csv examples/arena/card.json
```

Open `.rigorml-runs/batches/run/report.html`. The [example card](examples/arena/card.json) specifies the prediction unit, observed features, metric and budget. [Serve new rows or restore the original](benchmarks/system/ARENA.md#run-one-job).

**What changed on new data?** In a 30-task comparison, guarded search improved on the best starting choice on six tasks. Twenty-four stayed within the practical tie band. When Codex could write its own code on six additional tasks, Arena won two and lost four. Reading those entries led to a new optional specialist. On twelve further tasks, reserving one trial for the specialist helped six and tied six. The [study](benchmarks/system/arena16/README.md) includes every split, failure and cost.

[![Explore 60 tasks across four separate studies](assets/lab-arena.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.0/SuperML-1.6-Arena.html)

## Find a change worth testing

```bash
python -m rigorml eda demo .rigorml-runs/eda
python -m rigorml eda verify .rigorml-runs/eda
```

Open `.rigorml-runs/eda/report.html`. The example uses simulated demand. RigorML finds where the reference model makes large errors, tests whether discounts interact with traffic, and checks the simpler explanation that either variable alone could help.

On your data, choose independent rows, whole groups or a time split. Bring your own out-of-fold predictions or use the included reference. The report includes proposed follow-up tests that feed into `ideas rank`. [Use a CSV](benchmarks/system/DEEP-EDA.md#choose-the-split) · [Connect an existing model](benchmarks/system/DEEP-EDA.md#bring-your-model)

**How often did this help?** On 62 public development datasets the default policy improved on a fixed linear model in 25, tied in 35 and lost in two. Its median gain was zero. The exploratory policy improved in 48 and lost in 11. [Compare both policies and a random choice](benchmarks/system/DEEP-EDA.md#what-changed-on-62-datasets).

[![Explore 62 development datasets, including ties, losses and selected features](assets/deep-eda-study.png)](https://github.com/moti4k/RigorML/releases/download/v1.5.0/SuperML-1.5-study.html)

## Which idea is worth a fit?

Save an independent solution. Read source observations without ready-made hypotheses. Then rank a mix of original proposals and related experiments.

```bash
python -m rigorml ideas fresh "Forecast weekly store demand" --json
python -m rigorml ideas evidence "Forecast weekly store demand" --limit 4
python -m rigorml ideas rank "Forecast weekly store demand" --limit 4
```

The local queue covers **7,216 records across 763 method labels**. A high placement can earn a method a closer look. A paired development gain can raise it in the queue, a loss lowers it, and an uncertain result leaves its score unchanged.

On 16 matched classification tasks, the agent reached **89.17%** mean balanced accuracy with past results alone, **89.15%** with an added priority list and **88.89%** with just the task profiles. Keep the order advisory. [See the other panel and its failures](benchmarks/system/IDEAS.md#what-happened-on-held-out-data) · [Run the feedback example](benchmarks/system/IDEAS.md#learn-from-a-comparison)

On another eight regression tasks, independent design had the lowest mean relative RMSE. [Explore the actual source packets](benchmarks/system/reader116) and [what changed when we checked the target](benchmarks/system/IDEAS.md#regression--reading-the-actual-catalogue).

[![Explore paired gains, losses and the exact recipes behind each result](assets/idea-report.png)](https://github.com/moti4k/RigorML/releases/download/v1.4.0/SuperML-1.4-report.html)

## Does longer search help?

Across four feature-selection tasks, a longer search helped on average. Across five waveform tasks, a strong specialist made the biggest difference. **The final trial budget did not always give the best result.**

| Mean balanced accuracy | 1 trial | 4 trials | 8 trials | 16 trials |
|---|---:|---:|---:|---:|
| Feature selection · 4 tasks | 84.84% | 86.15% | 87.43% | **87.81%** |
| Waveforms · 5 tasks | 69.04% | 74.04% | 75.59% | **76.17%** |
| Same waveforms with an extra specialist | 88.56% | 88.56% | **89.26%** | 89.14% |

Each task contributes once after averaging three seeds. The specialist alone scored 88.10%. The first study uses public validation data and the second uses archive tests. Both froze the choices before grading. [Inspect individual tasks, extra compute and duplicate sensitivity](benchmarks/system/LOOPS.md)

## Choose a workflow

| If you need to… | Start here |
|---|---|
| Turn an ambiguous request into an experiment | [Research and data sourcing](skills/ml-research/references/fieldwork.md) · [Plan](skills/ml-plan/SKILL.md) |
| Improve a working model | [Preserve the control](benchmarks/system/CHALLENGE.md) · [Compare independent ideas](benchmarks/system/LAB.md) |
| Classify rows or complete signals | [Resume a search](benchmarks/system/LOOPS.md#use-it-on-your-own-data) · [Learn from 100 tasks](benchmarks/system/REPAIR.md) |
| Forecast over time | [Rolling evaluation](benchmarks/system/ORIGINS.md) · [Time and panel models](benchmarks/system/TEMPORAL.md) |
| Work with text, images or retrieval | [Classification](benchmarks/system/PROBABILITIES.md) · [Images](benchmarks/system/README.md#run-binary-image-classification-from-a-sealed-contract) · [Retrieval](benchmarks/system/README.md#run-a-document-retrieval-contract) |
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

Search **3,318 sources from 626 contests** with Python and the standard library. Select a contest, compare teams and trace a difference to a testable idea. No account is required.

```bash
python3.12 -m rigorml solutions --html solutions.html
python3.12 -m rigorml solutions --contest kelp-wanted
```

[![Solution explorer comparing teams in satellite image segmentation](assets/explorer.png)](benchmarks/campaign/SOLUTIONS.md)

The [catalog](benchmarks/campaign/SOLUTIONS.md) includes 36 organizer summaries, 2,478 ranked Kaggle writeups and 804 community links. The [code index](benchmarks/campaign/NOTEBOOKS.md) covers 85,295 programs and 39,614 code graphs. These collections overlap. Mentioning a technique can mean that it failed. Read the original passage and compare a matched control before transferring a claim.

[22 paper reviews](benchmarks/system/PAPERS.md) · [Search by meaning](benchmarks/system/SEMANTIC.md) · [MLE-bench pilot results](BENCHMARKS.md#mle-bench) · [Run the checks](CONTRIBUTING.md#verify-locally)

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
| [ml-research](skills/ml-research/SKILL.md) | Research ML techniques and compare approaches using primary sources and project evidence. |
| [ml-trading](skills/ml-trading/SKILL.md) | Research and test trading signals, forecast probabilities, portfolio rules and execution in HFT, crypto, prediction markets and other financial markets. Use for an offline backtest, signal audit or paper ledger. |
| [ml-verify](skills/ml-verify/SKILL.md) | Verify ML code, loss math, configurations, evaluation, and inference before expensive runs. |
| [using-rigorml](skills/using-rigorml/SKILL.md) | Choose the next step for an ML task, from data inspection and research to training, evaluation and deployment. |
<!-- END_SKILLS_TABLE -->

</details>

## Contribute

A failed transfer is useful. Include the data boundary, the matched control, the proposed change and both scores. [Contribution guide](CONTRIBUTING.md) · [Experiment journal](experiments/journal.md) · [License](LICENSE) · [Source history](SOURCE_SNAPSHOT.json)
