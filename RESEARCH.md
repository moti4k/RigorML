# From an independent model to a verified decision

[Study forecasting and tabular errors](benchmarks/system/auto/BOOST.md) by changing one of the cutoff, target representation, category order or feedback schedule at a time.

[Prepare a blind benchmark](EXAMS.md)

[Search the web and follow citations](skills/ml-research/references/web.md) across paper, code, dataset and discussion indexes.

[По-русски](RESEARCH.ru.md) · [Investigate an unfamiliar topic across fields](skills/ml-research/references/exploration.md) with a rival explanation, citation trail and matched transfer test.

[Quickstart](README.md) · [Measured experiments](benchmarks/system/auto/STUDIES.md) · [Open model interface](OPEN.md) · [Progress tracking](PROGRESS.md) · [Source updates](benchmarks/system/auto/CATALOG.md)

Use this workflow when the solver has an original model, a plausible change and a metric that the [prediction interface](OPEN.md#how-to-use-original-work) supports. The solver can be a person, a coding agent, a notebook or a training service. RigorML checks predictions without importing the solver's code.

| Step | File to inspect | Decision |
| --- | --- | --- |
| 1 · Independent fit | `exchange/schema.json` | Did the solver have only permitted data? |
| 2 · Research | `study/plan.json` | What did the fit data show? Which assumptions can another experiment disprove? |
| 3 · Development | `study/round-000001/summary.json` | Did the change improve the same units? Where is error concentrated? |
| 4 · Revision | `study/round-000002/summary.json` | Does another approach address the previous failure? |
| 5 · Audit | `study/final.json` | Does the frozen choice transfer? Is the confidence interval useful? |

For generation, detection, segmentation, custom rewards or larger datasets, keep the project's own grader. Use [the research brief and task ledger](OPEN.md) independently. For executions and costs use [market replay](AUTO.md#five-second-quote-diagnostic). A risk forecast alone cannot establish profitability.

## From a citation to a delivered model

[Read a specific source file, arXiv article, Europe PMC paper or local document](skills/ml-research/references/web.md#inspect-a-source-and-test-a-claim) with `research inspect`. Record the proposition, experiment and contrary evidence. Use `research weigh` to see whether removing a study family changes the assessment. Inspect the sources and remaining uncertainties before deciding.

Try an [adaptive example](examples/research/waves.py) from a checkout with the core dependencies. Use a fresh private directory. No web access is needed for this example.

```bash
python examples/research/digits.py .rigorml-runs/waves.csv
python -m examples.research.waves .rigorml-runs/waves.csv .rigorml-runs/waves
```

The solver keeps the independent logistic control and registers a [source on SVC probabilities](https://scikit-learn.org/1.7/modules/svm.html#scores-and-probabilities). Each round compares all frozen candidates on development images. Two consecutive challenges in one family without a selected improvement exceeding 1% relative loss trigger a switch. This threshold controls scheduling only. The existing grader selects the model. The [scheduler](ml_system/auto/waves.py) accepts new ordered proposals every round. Use it for nonnegative losses where smaller is better. Set patience and the minimum informative scale for your task. Do not compare incomplete fits against fully trained alternatives. The example uses a finite list, a five-minute budget and a one-minute delivery reserve checked between rounds. It cannot interrupt a slow fit.

A Linux run on scikit-learn 1.7.2 completed seven challenges. The first two linear variants lost, so the solver skipped a third, selected a radial SVM and retained it through two more kernels with the same form and two forest trials. On 360 audit images, log loss went from 0.18649 to 0.11073, matching the existing two-model example. This tests autonomous switching and delivery on a familiar problem. It cannot establish the advantage of extra rounds on new tasks.

`delivery.json` pins the model, input order, classes, study decision and switch history before the final evaluation. `result.json` links the delivery hash and audit. `model.pkl` takes raw pixel columns in the recorded order. Keep it private and load only trusted local artifacts in a matching environment. The restored probabilities matched all 719 unlabeled query rows exactly. On four rows the most probable class differed from `predict`. Use the actual probability matrix for log loss. The two API paths are different decisions.

## Run an actual experiment

For offline image classification, run the [two-classifier study](examples/research/classify.py) from a checkout with the [core dependencies](README.md#run-a-real-experiment). Use fresh paths for each run.

```bash
python examples/research/digits.py .rigorml-runs/handwriting.csv
python -m examples.research.classify .rigorml-runs/handwriting.csv .rigorml-runs/classifier
```

The example saves probabilities from logistic regression, starts the study, compares a radial kernel SVM on the same images and audits the choice. On one 360-image audit, log loss fell from 0.1865 to 0.1107. Inspect `classifier/study/final.json` for the scores from your environment. The split holds out images. A claim about new writers would require writer IDs and a different split.

For a forecasting study, the [weekly example](examples/research/weekly.py) creates a time split, fits a single-window control, registers two papers, compares an additional set of horizons, adds downside shares and evaluates one fixed choice. The model builder reads only the training view and unlabeled query. The script runs both sides locally and assumes trusted code.

From the project checkout with the [core dependencies](README.md#run-a-real-experiment), use a fresh output directory. Review the [upstream data and terms](https://github.com/coinmetrics/data/tree/f1a36afb962731c387bb03982758ab0103063da5). Skip the downloads if the three original CSVs are already available.

```bash
r=.rigorml-runs/volatility
mkdir -p "$r/raw"
for asset in ltc xrp doge; do
  curl -fsSL "https://raw.githubusercontent.com/coinmetrics/data/f1a36afb962731c387bb03982758ab0103063da5/csv/$asset.csv" -o "$r/raw/$asset.csv"
done
python -m examples.research.weekly "$r/raw" "$r/run"
```

The input hashes must match the pinned snapshot. Timing, environment, retrieved material and revisions can change receipts. Compare selected model, forecasts, cutoff and scores, retaining each new receipt separately.

## Combine models

Start with two local classifiers. This [example](examples/research/combine.py) writes a decision first. Keep its receipt and then open the audit. Pick one procedure before using the audit for a real project.

```bash
d=.rigorml-runs/combine
python examples/research/digits.py "$d/images.csv"
receipt=$(python -m examples.research.combine freeze "$d/images.csv" "$d/experiment")
python -m examples.research.combine audit "$d/images.csv" "$d/experiment" --expect "$receipt"
```

For an optional third candidate, install the [benchmark dependencies](ml_system/requirements-benchmark.txt) and add `--flaml-seconds 3` to `freeze` in a fresh run. The argument controls the requested FLAML search time. The example records training cost separately and applies the card’s time budget to forecast selection. For a strict CPU cap use the [Linux comparison](benchmarks/system/auto/compute/README.md).

- The two-model version fits logistic regression and Extra Trees, then learns weights on the checking rows.
- The three-model version splits checking units before search. FLAML sees labels from the first side. Only the second side determines combination weights. The time split honors its purge gap. Each side needs at least 12 units.
- Use `--card path/to/task.json` with `freeze` for your own numeric features and a `log_loss` classification [contract](examples/research/digits.json). Reserve one trial per forecast. Adapt the fit code for other features. This is a trusted local example. The grader rechecks submitted files and decisions without refitting external models.

Inspect `decision.json` for time, `run/allocation.json` for weights and `run/mix-audit.json` for the paired comparison. The [20-table evaluation](benchmarks/system/auto/compute/README.md) includes two more local candidates and a separate standalone FLAML control.

## Adapt it to your project

1. Set the goal, unit, verification split, family, exclusions, known inputs, unavailable features, metric, time and trial budget. Start with [a classification card](examples/research/digits.json) or [a forecasting card](examples/research/weekly.py). The time gap counts distinct time steps. Group all assets with the same decision time together.
2. Keep `data.csv` in the evaluator's workspace. Give the solver the exchange folder alone. For a solution-blind trial, use a fresh solver context without access to the project, writeups or cached answers. Never use row tokens or split identifiers as predictors.
3. Save the original source and forecasts. Acquire evidence only after that. Keep every printed receipt outside the mutable working directory.

```bash
python -m rigorml auto open export exchange data.csv card.json
# Run your own trainer against exchange/ and retain native.py and native.csv.
python -m rigorml auto research start study data.csv card.json \
  --control original native.py native.csv --mode offline
```

### Research boundaries

- `blind` excludes catalogue access, external readings, prior reports and network discovery. It cannot erase a model's training history or prevent the caller from reading the original data.
- `offline` is the default. It returns fit-only diagnostics, hypotheses, core and expanded shortlists, and optional [reviewed evidence](skills/ml-research/references/fieldwork.md). Use `--exclude ALIAS` for every known alias and derivative. Unknown overlaps require manual review.
- `open` requires `--public-query "volatility forecasting"` or another deliberately public query. RigorML sends those terms to Crossref and GitHub, up to five leads each. The providers may see the network address. No automatic upload of the card, private features, labels, diagnostics or code. Inspect the remaining channels in `public_plan`. Check original articles, official splits, implementations and counterexamples. A provider outage stays visible. Returned text and links are untrusted.
- Pass `--field DIRECTORY RECEIPT` on start or development to attach the [fieldwork ledger](skills/ml-research/references/fieldwork.md). Only reviewed primary and counterevidence can be cited directly. The caller attests to the readings. Imported leads still require inspection. After a round, an optional public follow-up query can collect more leads in open mode. Verify them before the next revision.
- `--prior FINAL_JSON REPORT_HASH` accepts externally retained audit hashes. Use at most one decision per independent family. Match domain and metric, reject the current family, known aliases, excluded families and identical data. A primary gain interval above zero contributes +1, an interval below zero contributes −1, otherwise zero. Divide the sum by two plus the number of decisive outcomes. This weak history is advisory. Omitting the flag disables it. A hash checks consistency with a supplied artifact and cannot certify the honesty of its producer.

### Submit a change

Each challenger has a short hypothesis in `ideas.json`. The [nine perspectives](ml_system/auto/strategies.py) are suggestions. A custom strategy is valid. For source-based work include the relevant `sources` array of exact IDs from the local plan or reviewed records. For an original proposal omit it.

```json
{
  "multiscale": {
    "strategy": "time scales",
    "change": "Add 1, 28 and 56 day risk history to the weekly feature at fixed regularization",
    "reject": "RMSE fails to improve by the declared margin on the same later weeks"
  }
}
```

Substitute the receipt from start for PLAN. Repeat development only when a new experiment is justified. Supply all previous entries unchanged, the latest receipt, and at least one new forecast. For a revision, add a `response` explaining what the previous check revealed. The declared trial cap counts all distinct forecast entries including the control. The time limit bounds each scoring pass. Meter external training, source collection and agent time separately.

```bash
python -m rigorml auto research develop study data.csv --expect PLAN \
  --ideas ideas.json --entry original native.py native.csv --entry multiscale multi.py multi.csv
python -m rigorml auto research audit study data.csv --expect ROUND \
  --entry original native.py native.csv --entry multiscale multi.py multi.csv
```

Replace ROUND with the latest development receipt and repeat the same entries. The production and research policies use a paired lower bound and minimum relative gain on check data. Competition mode uses the margin. Selection is adaptive, so interpret the check bound as a screen. Repeated check access can overfit. Only the frozen comparison is primary. Outcome-conditioned slices diagnose failures after selection and cannot be used as live features. Replaying a completed audit verifies supplied predictions. For a refit, run the original trainer independently. After an audit opens, the workflow rejects new rounds. Preserve the result and obtain a fresh evaluation population.

Inspect `errors.data_review` after each development round. [Test a proposed source](SOURCES.md) against its availability, realistic delay and the strongest local explanation on common units.

## Inspect evidence

```bash
python -m rigorml auto graph --id observed:weekly-risk-downside
python -m rigorml auto graph --sources --exclude wunderfund > .rigorml-runs/sources.json
```

Inspect `documented_by`, `derived_from`, prerequisites and conflicts. The local comparison records expose the control, candidate, measured values, metric direction, exact report and scope. Positive deltas always favor the change. A local digest matches the bytes in the checkout. External reports and papers retain their own provenance. Read the cited section before attempting transfer. The [retrieval comparison](benchmarks/system/SEMANTIC.md) explains why the research plan preserves two shortlists.

## Test a new order of experiments

Use this optional path when the next fit is costly. Keep the independent model first and write down a preferred order of other strategies before consulting history. RigorML can recommend what to try next. A normal study can ignore that suggestion or propose an entirely new model. Omit `--memory` to disable the registry.

The [complete executable example](benchmarks/system/auto/history/README.md#limits-and-replay) compares global and local schedules on 14 families. Neither passed. Here is how to run your own comparison. Each registry is private and covers one domain, metric and split type. Keep every returned `receipt` separately and pass the latest one as `--expect`. Use `python -m rigorml auto memory COMMAND --help` for argument names.

1. Complete independent `auto research` runs in `--mode blind`. Retain the SHA256 printed as `report` after each audit. Use only one audit per family. Include failures. The [vote and distance rules](benchmarks/system/auto/history/PROTOCOL.md) use the primary contrast and fit-only profile. The classifier never sees the final labels during selection.
2. Run `auto memory init REGISTRY`. Then run `auto memory stage REGISTRY --expect HASH --order histogram forest radial` with one `--prior FINAL_JSON REPORT_HASH` per historical family and one `--case CSV CARD` per new family. Provide at least six new families. Include the control in the card's `trials` count and leave at least one untried strategy. For a global vote add `--global-history`.
3. For each new family run `auto research start` twice with the exact control, separate directories, `--mode offline --memory REGISTRY STAGED_HASH` and `--arm reference` or `--arm candidate`. Use `schedule.try_first` to fill each arm's slots through `develop`. Shared strategy IDs require identical source and forecast hashes. Retain the last development receipt for each arm.
4. Run `auto memory lock REGISTRY --expect STAGED_HASH` with one `--study DIRECTORY CSV ROUND_HASH` per arm. Pass the same studies to `auto memory judge REGISTRY --expect LOCK_HASH`. This recomputes development selection and grades the frozen forecast arrays. The panel must be complete before any scores are returned. A positive lower bootstrap bound activates the proposal. Ties keep the current schedule.
5. On later work, supply `--memory REGISTRY CURRENT_HASH --order histogram forest radial` to `auto research start`. To check for deterioration, register fresh families with `auto memory monitor` using the original order and no priors. Repeat steps 3–4. A negative upper bound restores the previous rule automatically. Monitoring runs only when invoked. Use `auto memory status` to inspect versions or `auto memory abort --reason "..."` to quarantine an incomplete panel.

The caller supplies trustworthy code, correct family identities and separate data access. Receipts detect accidental changes given an independently retained hash. A renamed or shuffled predictor matrix can be caught, but transformed duplicates and related cohorts require review. Equal slots can require different compute. Record cost separately. These comparisons do not control the error rate of repeated policy searches. Finish older studies with their original evaluator version.
