<p align="center">
  <img src="assets/workflow.svg" width="100%" alt="SuperML · ML engineering for Codex and Claude Code">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#solution-explorer">Solution explorer</a> &nbsp;·&nbsp;
  <a href="GUIDE.md">Field guide</a> &nbsp;·&nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="README.ru.md">По-русски</a>
</p>

# SuperML

**Give your coding agent a way to test its ML ideas.** SuperML helps Codex and Claude Code inspect the data, find relevant research, compare models on the same examples and check the exported predictor.

> “Predict which customers will cancel. We have several rows per customer and can afford 12 fits. Compare against a simple baseline. Show where the new model loses.”

The agent should keep each customer in one split, check which columns existed before cancellation and freeze the metric before training. You get a prediction file, a paired comparison and a record of what ran. If the improvement disappears on new customers, keep the baseline.

[**Try SuperML Lab**](benchmarks/system/LAB.md) · [Compare 12 tasks against Codex](benchmarks/system/LAB-RESULTS.md) · [Search by meaning in English or Russian](benchmarks/system/SEMANTIC.md)

### Does the second attempt work?

[Open the offline report](https://github.com/moti4k/superml/releases/download/v1.2.0/SuperML-1.2-report.html) · [**100 classification tasks**](benchmarks/system/REPAIR.md) · [**22 papers with page references**](benchmarks/system/PAPERS.md) · [**Six trading rules after costs**](benchmarks/system/CROSSING.md)

SuperML preserved each first attempt, tested corrections on training folds and committed the selections before grading. Mean accuracy rose from 77.13% to 85.09% against a linear model. Strong fixed recipes reached 84.95%. The extra selection step has a much smaller, uncertain advantage. Excluding test vectors seen in training leaves both approaches at 84.94% after rounding. See the [five regressions and two-wave evaluation](benchmarks/system/REPAIR.md#results).

### What did the original solution miss?

[Freeze an answer and compare it with other teams](benchmarks/system/REFLECT.md) · [Test full reading against neural search](benchmarks/system/READERS.md) · [Test an analogy on new data](benchmarks/system/FLOW.md) · [See the GRU experiment](benchmarks/system/CONNECTOME.md)

A teacher can use historical observations or privileged training inputs. Both approaches might be called distillation. SuperML records which inputs each step received, turns the difference into a controlled trial and carries the result into later research with its limitations.

## Quickstart

### Add SuperML to your agent

**Codex** · Link the nine skills to a project. Keep the checkout in place.

```bash
git clone https://github.com/moti4k/superml.git
cd superml
python3.12 -m superml codex --project /path/to/your-project
```

Open the target project and ask `$superml:using-superml` to inspect the evaluator and propose one controlled experiment. [Install globally or remove the links](.codex/INSTALL.md)

**Claude Code** · Run in a Claude Code session.

```text
/plugin marketplace add moti4k/superml
/plugin install superml@superml
/reload-plugins
```

Start with `/superml:ml-plan`. For the Python tools below, run commands from a local checkout. [Local setup and other editors](GUIDE.md#agent-integrations)

### Run a real experiment

This CPU example uses an included scikit-learn dataset.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m superml doctor
python -m superml demo .superml-runs/demo
python -m superml audit .superml-runs/demo/run
```

Open `.superml-runs/demo/run/result.json`. Our run tied the control at **53.2042 RMSE** on 111 held rows. Both exports reproduced the predictions exactly. Repeat the command to verify the result without repeating its eight fits.

[Bring your own CSV](GUIDE.md#your-first-dataset) · [Task adapters](GUIDE.md#choose-an-adapter) · [Data boundaries](GUIDE.md#data-boundaries)

## Test independent ideas

[SuperML Lab](benchmarks/system/LAB.md) starts from a working solution. One branch investigates the development data. Another looks for analogous problems, reads source evidence and checks prior failures. Both register an experiment before seeing the other's proposal. The runner tests each distinct idea and allocates the remaining budget from measured results.

```bash
python -m superml brief "Generalize to machines never seen in training" --semantic --with-code
python -m superml lab run work/run train.csv config.json --family machines --control initial.py
python -m superml lab verify work/run
```

[Copy a self-contained example](benchmarks/system/LAB.md#run-the-complete-local-example) · [Review agent-written code](benchmarks/system/LAB.md#review-generated-code) · [Test an update and roll back](benchmarks/system/LAB.md#learn-across-tasks)

The default engine runs offline. Optional Codex sessions can propose fresh implementations. Keep one branch as a comparator. In a limited budget, reserving slots for more agents can crowd out better experiments.

## Keep the first solution

Ask the agent to save a working model before consulting external recipes. [Challenge](benchmarks/system/CHALLENGE.md) accepts standalone Python scripts. It records every attempt, scores pooled out-of-fold predictions, sends one finalist to confirmation and preserves the original for serving.

Use [Study](benchmarks/campaign/STUDY.md) on development data to investigate what the first model missed. It connects data checks, papers, ranked teams, notebook cells and unsuccessful tests. Open the HTML locally.

```bash
python -m superml study "Forecast demand with changing seasons" --html research.html
python -m superml study --contrasts --contest m5-forecasting-accuracy
python -m superml atlas --out code.html
```

| Evidence | What you can inspect |
| --- | --- |
| **85,295 programs** · 722 contest tags | 39,614 code graphs with 343,205 dependency edges |
| **2,478 top-ten posts** · 538 competitions | Within-contest differences between distinct ranks in 334 competitions |
| **988 programs inspected for call chains** | 5,177 chains with cell locations and potential look-ahead checks |

These catalogs overlap. Author ranks, final team placements and measured effects describe different evidence.

## Solution explorer

Search **3,318 sources from 626 contests** with Python and the standard library. Select a contest to compare teams, open a source and turn one difference into a local experiment. No account or API key required.

```bash
python3.12 -m superml solutions --html solutions.html
python3.12 -m superml solutions --contest kelp-wanted
python3.12 -m superml brief "Forecast energy demand with short histories"
```

[![Solution explorer comparing the top teams in satellite image segmentation](assets/explorer.png)](benchmarks/campaign/SOLUTIONS.md)

The [source guide](benchmarks/campaign/SOLUTIONS.md) distinguishes 36 organizer summaries, 2,478 ranked Kaggle writeups and 804 community links. A method can appear in a writeup because it **failed**. Inspect the passage, look for a matched control and check [reported gains and failures](benchmarks/campaign/NOTEBOOKS.md) before transferring it.

For blind evaluation, freeze the initial plan before opening solutions. Use `--exclude SLUG` consistently and check the [competition protocol](skills/ml-competition/SKILL.md).

## What changes with SuperML?

In a [12-dataset pilot](benchmarks/system/LAB-RESULTS.md) with extra training, Lab improved **two** first Codex programs and kept **ten** under the default confirmation policy. Contest mode won five, tied four and lost three. After Codex had a separate chance to revise its program, the default improved one task and retained eleven on a single seed. These comparisons do not establish superiority at equal cost.

In a [retrospective comparison](benchmarks/system/METRIC-POLICY.md), an ordinary Codex session chose among prediction rules from a score table. SuperML used individual out-of-fold predictions from the same fits. We replayed 90 archived choices across 45 splits, counting each task once.

| Scope | SuperML wins | Ties | Codex wins |
|---|---:|---:|---:|
| All 32 tasks | **16** | 4 | 12 |
| Log loss | **6** | 0 | 1 |
| [F1](benchmarks/system/F1.md) | 1 | 0 | **3** |
| RMSE | 4 | 0 | 4 |

The interval for net wins per task spans zero. These tasks helped shape the rule. A separate [12-dataset test](benchmarks/system/METRIC-POLICY.md#c105--does-every-fold-need-to-agree) found that pooled calibration beat SuperML’s transfer rule on 11 tasks. Requiring agreement from every fold made it worse on eight.

[A separate test of the protected original](benchmarks/system/CHALLENGE.md) ran 192 fits on nine public datasets across 16 splits. The system kept the original 14 times, won once and lost once. The loss came after a seasonal change. This comparison used one fixed agent-authored solution and additional training for alternatives. A fair end-to-end comparison against fresh agents at equal budgets remains open.

**MLE-bench** · Seven of 75 tasks have local pilots. Four cleared a reference medal threshold on all three seeds. SuperML has no official agent rank. [Task scores, estimated placements, agent reviews and FLAML comparisons](BENCHMARKS.md)

## Choose a workflow

| Your task | First useful check |
|---|---|
| [Tabular prediction](benchmarks/system/INVESTIGATION.md) | Audit duplicates and entity overlap, then test one feature group on matched folds |
| [Text and probabilities](benchmarks/system/CALIBRATION.md) | Separate confidence changes from changes in predicted labels |
| [Vision](benchmarks/system/README.md#run-binary-image-classification-from-a-sealed-contract) | Keep related images together and verify the exported classifier |
| [Retrieval](benchmarks/system/README.md#run-a-document-retrieval-contract) | Measure candidate recall before changing the reranker |
| [Forecasting](benchmarks/system/ORIGINS.md) | Recreate each forecast date with only the information available then |
| [Research and competitions](benchmarks/campaign/RESEARCH-INDEX.md) | Follow evidence from a paper or a team report to [code dependencies](benchmarks/campaign/NOTEBOOKS.md) |
| [An existing predictor](benchmarks/system/PROBABILITIES.md) | Compare two prediction files on the same held rows and groups |
| [Market data](GUIDE.md#market-data) | Check observation times, execution assumptions and costs |

The [field guide](GUIDE.md) lists the supported runners. Bring your own trainer and evaluator for custom architectures and other modalities.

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
| [using-superml](skills/using-superml/SKILL.md) | Choose the next step for an ML task, from data inspection and research to training, evaluation and deployment. |
<!-- END_SKILLS_TABLE -->

</details>

## Contribute

A failed transfer is useful. Include the data boundary, the matched control, the proposed change and both scores. [Contribution guide](CONTRIBUTING.md) · [Experiment journal](experiments/journal.md) · [License](LICENSE) · [Source history](SOURCE_SNAPSHOT.json)
