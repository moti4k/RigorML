# Bring your own solution

[Start here](README.md) · [Measured trade-offs](benchmarks/system/auto/OPEN.md) · [Managed projects](AUTO.md) · [Run remotely](STUDIO.md#remote-handoff)

The agent chooses the modeling approach. Keep the project's evaluator, original model, information boundary and resource envelope. If the task is generation, segmentation, control or another problem with its own metric, use that evaluator directly. You can use the planning and progress tools on their own.

| Situation | Useful next step |
| --- | --- |
| The goal is known, data are missing | `python -m rigorml auto brief "Forecast next week's demand" --data missing --domain series` |
| There is a native trainer or an original idea | Keep it runnable. Compare predictions using `auto open` if the metric fits. |
| Numeric features might interact | Test a generated transformation, its two parts and the simpler controls below. |
| Selection is unstable | Precommit one resampled mixture using `auto mix` if multiple models can be served. |
| A specialized metric or split is required | Use a task-specific implementation. Record acceptance tests with `auto track`. |
| The user needs a historical trading study | Use the [time, price and cost checks](AUTO.md#five-second-quote-diagnostic) and keep no action as a baseline. |

`auto brief` writes a research plan to stdout. It does not browse. Use `--mode open` to generate search terms from a public description. Have a separate reader follow primary links and record the actual methods, evidence, dates and limitations. For blind comparisons, use `--mode blind` and withhold source material until the independent design is locked. When additional data would change the experiment, identify the observation, coverage gap and access cost. Ask for user input only on consequential unknowns or actions that require approval.

### Pick a decision and grader

`auto brief` writes a plan. The optional `--track` directory keeps its tests, dependencies and next action across sessions. Start one project for each decision.

```bash
python -m rigorml auto brief "Rank candidates per query" --purpose competition --domain retrieval --metric ndcg10 --mode blind
python -m rigorml auto brief "Forecast weekly demand" --purpose production --domain series --metric rmse --track .rigorml-runs/demand
python -m rigorml auto brief "Segment unseen scenes" --purpose research --domain vision --metric Dice --native
python -m rigorml auto brief "Replay passive fills" --purpose research --domain market --metric "net outcome" --mode offline
```

| Purpose | First decision | Evidence to keep |
| --- | --- | --- |
| Competition | Reproduce the official scorer and cutoff | Held predictions, fold reversals and replay of the deliverable |
| Production | Specify the incumbent, error costs and resource limits | Drift, subgroup errors, tail latency and a rollback test |
| Research | Define the falsifier and replication unit | Matched ablation, failed trials and independent repeat |

Look at `decision.path` and `decision.contract`. For supported aligned metrics `decision.card_fields` contains partial fields to merge into [a project card](examples/auto/open.json). Complete the split, inputs, target and cost budget from the actual task. A name match alone cannot establish metric equivalence. Custom metrics keep their original evaluator, and `--native` keeps one even for a known metric. Market briefs stay in historical simulation. Use [the tracker](PROGRESS.md) with any trainer.

[Review source gaps](SOURCES.md) from the brief or after inspecting development errors. Add a custom measurement with a mechanism, sample and control.

## Review and revise your model

Use the [research workflow](RESEARCH.md) to lock an independent forecast, collect evidence, check a challenger, respond to its errors and close the study. Try the [real volatility example](RESEARCH.md#run-an-actual-experiment) or [compare the measured results](benchmarks/system/auto/STUDIES.md).

## Try the interface locally

Run from the checkout in the [core environment](README.md#run-a-real-experiment). This example makes a synthetic regression problem and a stand-alone kernel model. No network or hosted agent is involved.

```bash
r=.rigorml-runs/measurement
python examples/auto/measurement.py "$r"
python -m rigorml auto open export "$r/exchange" "$r/input.csv" examples/auto/open.json
python examples/auto/kernel.py "$r/exchange" "$r/kernel.csv"
python -m rigorml auto open freeze "$r/run" "$r/input.csv" examples/auto/open.json \
  --control boost --entry kernel examples/auto/kernel.py "$r/kernel.csv"
```

Save the last printed receipt off the run directory. Choose the decision policy **before scoring**. Replace the uppercase placeholders with the appropriate receipts.

- For the original single choice run `python -m rigorml auto open audit "$r/run" "$r/input.csv" --expect CHOICE --entry kernel examples/auto/kernel.py "$r/kernel.csv"`.
- For a mixture, use the next two commands instead. The first takes the choice receipt. The second takes the resulting allocation receipt.

```bash
python -m rigorml auto mix freeze "$r/run" "$r/input.csv" --expect CHOICE
python -m rigorml auto mix audit "$r/run" "$r/input.csv" --expect ALLOCATION \
  --entry kernel examples/auto/kernel.py "$r/kernel.csv"
```

The default `--rule vote` uses bootstrap selection frequencies. For log loss, Brier score and RMSE, `--rule stack` on `mix freeze` learns nonnegative weights summing to one on the checking sample. RMSE uses scaled squared error. The penalty shrinks with the number of checking units. Equal checking predictions share a coefficient.

Use `--rule reserved-stack` if an external learner needs a separate tuning set. Give that learner only the first side returned by [partition](ml_system/auto/stacking.py) inside development. The second side supplies weights. The flag cannot undo earlier access to its labels. The [executable example](RESEARCH.md#combine-models) shows the boundary. The audit replays the saved rule.

### Does a weak model help the mixture?

An individual validation loss cannot tell you what another model contributes. On [micro-mass](benchmarks/system/auto/amlb_local/README.md), dropping the weakest individual raised held log loss from 0.4970 to 0.6360. On segment, dropping it helped slightly. Test the actual combination when that decision matters.

After `auto open freeze` above, take this path **before any audit**. Save each printed receipt separately and substitute it in the next command. Use the same external entries as in the original run.

```bash
python -m rigorml auto mix freeze "$r/run" "$r/input.csv" --expect CHOICE --rule stack
python -m rigorml auto contribution freeze "$r/run" "$r/input.csv" --expect ALLOCATION
python -m rigorml auto contribution audit "$r/run" "$r/input.csv" --expect CONTRIBUTION \
  --entry kernel examples/auto/kernel.py "$r/kernel.csv"
```

The first two steps lock the full allocation and every reduced allocation. Each removal refits the remaining weights on the same development rows. Models with identical predictions there are removed as one group. The optional `reserved-stack` rule preserves the original partition. Allow one extra weight fit per distinct group. The base learners are never retrained.

The last command checks the receipts and writes the usual audits plus `contribution-audit.json`. A positive `loss_increase` means removal hurt the held metric. Report the full stack even if a reduced version wins. Each 95% paired interval describes one exploratory contrast, conditional on the fitted models. Confirm any pruning decision on fresh data and measure actual inference cost. For binary ROC AUC, use the separate [ranking study](benchmarks/system/auto/tabular_replay/README.md).

Inspect `choice.json` for the formula, fit-only scaling, assumptions and each checking score. `audit.json` contains the fixed comparison and exploratory contrasts. For the mixture, read `allocation.json` and `mix-audit.json`. Positive gains mean lower error. The paired interval is in **absolute** metric units. It is conditional on the fitted models and cannot establish generalization across tasks.

### How to use original work

1. Adapt [the card](examples/auto/open.json). Specify the full [split contract](ml_system/deep_eda/design.py), including blocked groups or time with any gap. Drop unavailable inputs. The exchange accepts any non-market domain name with an applicable row metric. Available measures are log loss, Brier score, accuracy, RMSE, MAE and grouped NDCG@10. For forecasting specify `forecast` and use time. For ranking specify `ranking` and use groups. One label column, 60–150,000 rows, 1–256 features and up to 6M input cells. Use native tooling outside these limits.
2. Share only `exchange/` with the solver in an isolated evaluation. The original table stays with the evaluator. Inspect `fit.csv`, `query.csv` and `schema.json`. Never use `token`, `__unit` or `__series` as predictors. Fit preprocessing on training rows only. Preserve causal order for temporal features. Neither the exchange nor receipts sandbox processes with access to the full input.
3. Produce one CSV per original solution. Include exactly `token,prediction` or `token,p0,p1,…` with the class order from the schema. Keep the implementation and its dependencies. Use `--entry NAME CODE CSV` once per solution and repeat each entry in the same order during audit. Source files are hashed, never executed by the evaluator. Verification rechecks the supplied files. It cannot certify how an external model was trained. Require an independent refit before relying on such a model.
4. Choose `--control NAME`, including an original entry when appropriate. Use `--external-only` with two or more entries to skip the numeric proposals. A custom vocabulary, architecture or trainer needs no edit to the internal recipe menu. `trials` counts forecast sets including the control. Reserve six slots for local discovery. Screening, library reads and retraining have separate costs. `seconds` is checked around local fits and selection. External training and replay need their own resource limits.

### Selection and discovery

In the default research and production modes a challenger must beat the control by the declared relative margin and pass a paired resampling screen adjusted for the number of alternatives. Competition mode uses the margin alone. The comparison uses error rate for accuracy. These are selection rules, not significance claims. With very few checking units or near-perfect controls the conservative rule can keep the starter. For `auto mix`, 512 common resamples vote on checking losses. Duplicate predictions share votes, tied winners split each vote, and time splits use consecutive circular blocks. Validate chronology and block lengths on the actual task. A mixture also pays for every nonzero member at inference.

Numeric discovery looks for a useful pair on up to 4,096 fit rows. It screens at most twelve coordinates, including a random subset, against linear residuals. A symmetry or interaction supplies a numerator and divisive gain control supplies a multiplier. The test compares the raw linear and boosted controls, each ingredient, both separate and their product added last. Review the [math and limitations](benchmarks/system/auto/OPEN.md). Use `python -m rigorml auto graph --metric rmse --exclude FAMILY` for the measured graph. Exclusions match whole family names case-insensitively. Provide every alias. The graph includes prior audit results, so leave it closed for blind tasks.

## Keep a long project on track

```bash
python -m rigorml auto track init .rigorml-runs/plan examples/auto/checks.json
python -m rigorml auto track record .rigorml-runs/plan data.1 active "Check duplicate groups" --expect HEAD
python -m rigorml auto track record .rigorml-runs/plan data.1 passed "No group crosses the split" \
  --expect NEW_HEAD --evidence /path/to/actual-check.json
python -m rigorml auto track status .rigorml-runs/plan --expect LATEST_HEAD --full
```

For a staged project try the [versioned tracker](PROGRESS.md). It can start directly from a brief, account for attempts, propose a next experiment and attach to Studio. [Scientific checks](SCIENCE.md) support native predictions and exact algebraic counterexamples.

Use a fresh private directory and a list of concrete tests. Preserve each new receipt separately. Read `PROGRESS.md` on restart. Checks can be open, active, blocked or passed. A changed or missing proof becomes stale. Keep immutable copies of the logs. Inspect the result before marking a check passed. A checksum can detect a change but cannot decide whether a test is meaningful. Use only a trusted local tracker. The event chain stores private file locations and should stay out of public repositories. A stale writer or a truncated history fails verification against the last independently saved receipt.

## Compare two machines

The same CSV can be read slightly differently across machines. For a new
study you can pin the input before paying for training. Run on both hosts
in the same environment as the evaluator.

```bash
python -m rigorml auto open inspect "$r/input.csv" > "$r/host.json"
```

Compare the two JSON objects. The default here is round-trip float parsing.
Use `--precision default` to diagnose a legacy pandas workflow. Copy the
whole `csv_receipt` field from one trusted reference into the top level of
the **same** run card on both hosts. Keep that card for export and freeze.
For the example above, create a new card before the first export.

```bash
python - "$r" <<'PY'
import json
from pathlib import Path
import sys
r = Path(sys.argv[1])
card = json.loads(Path("examples/auto/open.json").read_bytes())
card.update(json.loads((r / "host.json").read_bytes()))
with (r / "pinned.json").open("x", encoding="utf-8") as file:
    json.dump(card, file)
PY
python -m rigorml auto open export "$r/pinned-exchange" "$r/input.csv" "$r/pinned.json"
```

This checks raw bytes, types, column order, parsed values and missingness.
The example kernel reads the precision from the exported schema. For other
trainers match that setting, including any earlier CSV or TSV preparation.
Cards without this field keep the existing parser. The check uses a full
in-memory DataFrame. For large feeds see [partitioned processing](PARTITIONS.md).
Use the original checkout and pins when replaying earlier sealed studies.

Train against the same exchange on both hosts. Bring the two forecast
files together and use the export receipt above. Pick a tolerance before
you compare. This example uses a maximum absolute error of one millionth.

```bash
python -m rigorml auto open parity "$r/pinned-exchange" reference.csv candidate.csv \
  --expect "$EXPORT_RECEIPT" --atol 0.000001
```

The comparison aligns rows by token, verifies the exchange and requires
no held labels. It reports the largest value change per row, summarized
by its maximum and 99th percentile, plus class changes for probability
vectors. Exceeding tolerance or changing the winning class returns exit
code 1. Keep file receipts and code versions independently. The check
detects disagreement but cannot prove who trained a model. Small changes
in average loss can hide large changes in individual predictions.

## Check classification files and roll back locally

Check a probability CSV against the sample file before any submission. Only use this for one probability or a mutually exclusive class distribution. The command keeps IDs as text, checks their order and uniqueness, verifies headers and row counts, and requires finite probabilities in [0, 1]. Multiple probabilities must add to one within 0.000001. A receipt covers the exact bytes of both files and the alignment rule. Keep it outside the working folder.

For example, the [historical Leaf export](benchmarks/system/LAB-EXAMS.md) uses one ID and 99 probability columns. With the permitted public CSVs in a separate directory, run the following from the checkout. Use a fresh destination.

```bash
python -m benchmarks.system.lab_leaf "$public" "$dest" --seed 41
python -m rigorml auto check-probabilities "$dest/submission.csv" \
  "$public/sample_submission.csv" --id id
```

For the [local production example](benchmarks/system/ARENA.md), keep the incumbent as well as the selected predictions. After the walkthrough, reproduce the incumbent in a new file and check it against the original receipt.

```bash
python -m rigorml lab arena predict "$work/run" "$work/train.csv" "$work/query.csv" \
  "$work/incumbent.csv" --expect "$key" --backup
python -m rigorml auto check-probabilities "$work/incumbent.csv" "$work/query.csv" \
  --columns p0 p1 > "$work/incumbent.json"
python -m rigorml auto check-probabilities "$work/predictions.csv" "$work/query.csv" --columns p0 p1
python -m rigorml lab arena predict "$work/run" "$work/train.csv" "$work/query.csv" \
  "$work/restored.csv" --expect "$key" --backup
previous=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$work/incumbent.json")
python -m rigorml auto check-probabilities "$work/restored.csv" "$work/query.csv" \
  --columns p0 p1 --expect "$previous"
```

With unkeyed predictions the checker can verify row count and subsequent byte identity only. Confirm the initial ordering and class meanings with the native predictor. Keep a stable key whenever possible. These commands create and verify files locally. Deployment, external submission, platform acceptance and real-world performance require separate checks.
