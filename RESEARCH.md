# From an independent model to a verified decision

[Quickstart](README.md) · [Measured experiments](benchmarks/system/auto/STUDIES.md) · [Open model interface](OPEN.md) · [Progress tracking](PROGRESS.md)

Use this workflow when the solver has an original model, a plausible change and a metric that the [prediction interface](OPEN.md#how-to-use-original-work) supports. The solver can be a person, a coding agent, a notebook or a training service. RigorML checks predictions without importing the solver's code.

| Step | File to inspect | Decision |
| --- | --- | --- |
| 1 · Independent fit | `exchange/schema.json` | Did the solver have only permitted data? |
| 2 · Research | `study/plan.json` | What did the fit data show? Which assumptions can another experiment disprove? |
| 3 · Development | `study/round-000001/summary.json` | Did the change improve the same units? Where is error concentrated? |
| 4 · Revision | `study/round-000002/summary.json` | Does another approach address the previous failure? |
| 5 · Audit | `study/final.json` | Does the frozen choice transfer? Is the confidence interval useful? |

For generation, detection, segmentation, custom rewards or larger datasets, keep the project's own grader. Use [the research brief and task ledger](OPEN.md) independently. For executions and costs use [market replay](AUTO.md#five-second-quote-diagnostic). A risk forecast alone cannot establish profitability.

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

## Inspect evidence

```bash
python -m rigorml auto graph --id observed:weekly-risk-downside
python -m rigorml auto graph --sources --exclude wunderfund > .rigorml-runs/sources.json
```

Inspect `documented_by`, `derived_from`, prerequisites and conflicts. The local comparison records expose the control, candidate, measured values, metric direction, exact report and scope. Positive deltas always favor the change. A local digest matches the bytes in the checkout. External reports and papers retain their own provenance. Read the cited section before attempting transfer. The [retrieval comparison](benchmarks/system/SEMANTIC.md) explains why the research plan preserves two shortlists.
