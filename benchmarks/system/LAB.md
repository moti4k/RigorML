# SuperML Lab

For a single local portfolio with domain starters and paired changes use [Lab Arena](ARENA.md). This page describes the two-branch workflow with isolated user scripts.

[Results on 12 tasks](LAB-RESULTS.md) · [Retrieval](SEMANTIC.md) · [Diagnostics and routing](SPECIALISTS.md) · [Benchmark coverage](LAB-EXAMS.md)

**Start with a working predictor. Test two independent alternatives. Keep a recoverable decision.**
Use Lab for one-target CSV classification and regression, including short text, grouped observations, time series and flat numeric representations. A runnable first answer from Codex or Claude Code can serve as the control. For raw images, stateful callbacks, multi-output metrics and retrieval, choose a [native evaluator](../../GUIDE.md#choose-an-adapter). Keep the same separation of proposal, selection and grading.

```mermaid
flowchart TD
    C["Freeze inputs, evaluator, budget and splits"] --> O["Fit and keep original"]
    O --> D["Inspect development data"]
    D --> A["A · infer a mechanism from the data"]
    D --> B["B · look for related mechanisms and counterexamples"]
    K["Allowed sources and approved development history"] --> B
    A --> F["Seal proposals before scoring either one"]
    B --> F
    F --> T["One full test per distinct proposal"]
    T --> U["Spend remaining budget on development evidence"]
    U --> V["Freeze one finalist or keep original"]
    V --> W["Compare on separate confirmation units"]
    W --> X["Lock decision and backup"]
    X --> Y["Audit once and save predictions"]
    X --> Z["Serve with the same model"]
```

## Test a missed idea

For open research, choose `--engine author --analogy --read-all` to let A formulate an independent mechanism and B read all eligible method cards. Add `--study PATH` for a reviewed [reflection ledger](REFLECT.md) from another family. Lab snapshots those lessons at the start. Only B sees them. Read-all adds a hosted session. The default lightweight mode remains useful when the same model would be selected. See the [paired measurement](READERS.md) and [time-series study](FLOW.md).

## Run the complete local example

Activate the [Python environment](../../README.md#quickstart) in a checkout. Default isolation uses Bubblewrap on Linux and sandbox-exec on macOS. This exercise runs offline and writes to a new temporary directory. The deliberately curved signal tests whether a nonlinear alternative can replace a linear baseline on new devices.

```bash
set -e
work=$(mktemp -d)
export work
python - <<'PY'
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(os.environ["work"])
rng = np.random.default_rng(42)
x = rng.normal(size=720)
data = pd.DataFrame({"device": np.repeat(np.arange(120), 6),
                     "signal": x, "y": x*x + rng.normal(0, .1, len(x))})
data.to_csv(root / "train.csv", index=False)
pd.DataFrame({"device": [121, 122], "signal": [0.1, 1.7]}).to_csv(
    root / "serve.csv", index=False)
PY
cat > "$work/config.json" <<'JSON'
{
  "task": {"name": "sensor", "target": "y", "metric": "rmse",
           "split": "group", "group": "device"},
  "brief": "Estimate a signal on previously unseen devices.",
  "folds": 3, "max_fits": 16, "seed": 42, "timeout": 300
}
JSON
python -m rigorml lab run "$work/run" "$work/train.csv" "$work/config.json" \
  --family sensors --stop development
python -m rigorml lab resume "$work/run"
python -m rigorml lab verify "$work/run"
python -m rigorml lab predict "$work/run" "$work/serve.csv" "$work/out.csv"
python -m rigorml lab predict "$work/run" "$work/serve.csv" "$work/base.csv" --backup
paste "$work/out.csv" "$work/base.csv"
```

The example checks four pipelines with three folds and one refit each. In the macOS smoke run, `trial3` reduced audit RMSE from 1.197 to 0.312 on 180 rows. That is a plumbing check on simulated data. The example uses different output names because prediction files are created once. Keep the work directory private. Preserve the environment, source CSV, models and run folder if you want to resume.

## Choose a research mode

| Goal | Options to add to `lab run` | How ideas enter the experiment |
|---|---|---|
| Preserve your own solution | `--control /path/to/initial.py` | The trusted script is fit first. Defaults are an additive model or unigram text control. |
| Repeat a local experiment | `--engine offline` | Deterministic proposals from diagnostics and compatible recipes. No hosted calls. |
| Ask two models to reason about the task | `--engine codex --model-a MODEL_A --model-b MODEL_B` | Separate ephemeral Codex sessions choose recipes and record how to disprove them. Omit the model flags to use the CLI default. |
| Try an original implementation | `--engine author` | Each session writes its own estimator. Both outputs require review before execution. |
| Study the contribution of the library | `--no-retrieval` | Keep two proposals and the same fit cap. Skip the catalogue and code search. Disable learned history and the policy registry. |
| Isolate a branch | `--branches a` or `--branches b` | A uses only development information. B may retrieve sources. The coordinator can still spend remaining trials. |
| Select a specialist | `--route auto --history /path/to/approved.json` | Use compatible development comparisons from other source families. The default without history falls back to general. See [record format](SPECIALISTS.md). |
| Inspect the inputs before proposing | `--stop packets` | Read `packets.json` as the supervisor. Give a proposer only its own entry. Resume without changing the saved inputs. |

Claude Code can write the control and coordinate the local CLI. The automated hosted engines currently invoke the Codex CLI. Verify the available model names and access on the running account. Hosted proposals send the brief, feature names, aggregate observations and permitted context to the configured model. Keep private identifiers out of the brief and schema. Use offline mode for restricted tasks. A request to disable retrieval leaves the base model's prior knowledge and built-in recipes intact.

A hosted run can opt into `--rescue-model MODEL`. On the first adaptive step, if no initial candidate clears the margin after the instability penalty, a single fresh session sees the brief, split, metric, development scores and untried choices. It can replace the coordinator's proposed recipe within the remaining budget. A timeout or unusable response keeps the original allocation. A request receipt prevents duplicate calls after interruption.

The hosted sessions start in separate scratch directories with read-only permissions. They request typed responses, disable web search and reject unexpected tool events. The supervisor uses the saved model, prompt digest, time and usage receipt. A reads the brief, development observations and choices. B additionally sees [allowed evidence](SEMANTIC.md), specialist checks, queries and relevant failures. The model cannot set its own score. B may return an original hypothesis if a source is incompatible.

### Review generated code

```bash
python -m rigorml lab run "$work/authored" "$work/train.csv" "$work/config.json" \
  --family sensors --engine author
# Review the returned draft files, frozen.json and the printed digest.
python -m rigorml lab resume "$work/authored" --reviewed REVIEWED_SHA256
```

The approved digest binds the complete proposal set. Check `fit(x, y, *, metric, seed)`, fold-local preprocessing, compute, file access and imports. Return a joblib-serializable estimator with `predict` for regression or `classes_` and `predict_proba` for classification. Reject inappropriate code. Changing a registered script requires a new run. Treat user controls and saved models as trusted executable inputs.

Strict mode blocks network access and masks the run folder and training CSV from fit workers. Hide other copies with repeated `--hide FILE`. Workers see development labels and may see other paths. The review and hashes help catch mistakes. Malicious code or a privileged operator requires a separate security boundary. `--isolation phases` disables OS isolation for trusted development checks and is unavailable for authored code.

### Try a retrieved model

Add `--transfer` to an offline two-branch run for a bounded experiment. Depending on the development schema, B looks for an eligible class-conditional method, supervised text weighting or a radial kernel regressor. A new estimator enters the options only when the mechanism has an allowed source and its declared requirements hold. Compare against a run without the flag on the same contract. Do this before using either audit to choose another trial. The [first comparison](LAB-RESULTS.md#turning-sources-into-estimators) includes both improvements and regressions.

## Evaluation contract

1. **Declare the population.** Set `task.split` to `iid`, `group` or `time`. Set `task.group` for repeated units, `task.text` for text and `task.time` for ordered observations. Combining time and group evaluates entities first observed in the later window. Use time alone for future observations of known entities. Supplying `--image` identifies an existing flat feature representation. Drop identifiers and inputs unavailable at serving.
2. **Freeze the clock.** See [delays, horizon and embargo](CHALLENGE.md#delayed-inputs-and-variable-label-maturity). Use `task.gap` in observed time units. Optional top-level `available_at` and `label_end` name columns. Identical times stay together. If any target at a training instant has yet to resolve by the boundary, the entire instant is purged. Record actual data release times. A clock column cannot detect an incorrect feature join.
3. **Choose the budget.** Reserve 3–12 complete trials including the control. Each costs `folds + 1` top-level fit calls. Failed and interrupted challengers consume their reserved charge. The cap excludes internal searches, hosted inference and serving. `timeout` applies per worker. Controlled comparisons need separate wall time and internal work accounting.
4. **Investigate only development data.** The last quarter of time units or a seeded quarter of independent units is reserved for audit. A quarter of the remainder goes to confirmation before applicable purges. Use [the coverage record](SPECIALISTS.md) to see which interactions and text probes were actually checked. A proxy warning warrants a feature availability audit.
5. **Test both ideas.** Keep both hypotheses even when the code is identical. Score a shared implementation once. The adaptive controller discounts unstable fold gains, tries a different representation after weak results and tests related alternatives after a strong result. It also checks fixed equal averages of up to three components against the pooled out-of-fold predictions. No weights are fitted on held units.
6. **Choose the purpose in advance.** Default `production` requires a gain above the margin, a majority of improved folds and the latest time fold when applicable. One finalist must then clear a paired 95% bootstrap lower bound on confirmation. The default requires at least eight units and 950 valid draws of 1,000. For time data set a justified `time_block`. Blocks linked by a common entity are resampled together. `--purpose contest` permits a positive pooled development winner despite inconclusive confirmation and reports `uncertain`. A failed confirmation computation returns the backup. A narrow win can reverse.
7. **Audit the locked choice.** The supervisor recomputes metrics from ordered predictions. The optional [state guard](CHALLENGE.md#how-a-replacement-earns-its-place) falls back to the control on unsupported rows. Reuse the decision for serving. Once audit results influence a new experiment, treat that population as development.

| Artifact | Question it answers |
|---|---|
| `run.json`, `folds.json`, `packets.json` | Which source, environment, splits, evidence receipts and diagnostic coverage were used? |
| `proposal-*.json`, `frozen.json`, `review.json` when applicable | Who proposed what, under which constraints, at what cost? |
| `trial*.json`, `arms/`, `shortlist.json` | Which hypotheses earned another trial and how did each perform on the same development rows? |
| `decision.json`, `audit.json`, prediction archives | Which predictor was chosen, how certain was the confirmation, how often did it fall back and what did the audit find? |

Run `lab resume RUN` after an interruption. Run `lab verify RUN` to check hashes and recompute decisions from the saved predictions in the original environment. Verification does not refit models. Keep an independent evaluator and hide the entire supervisor directory from proposers on externally graded tasks.

## Learn across tasks

The versioned [policy registry](../../ml_system/evolution.py) uses a finite list of rounds. It supports four changes to data-only settings.

| Level | Candidate change |
|---|---|
| `knowledge` | Store positive and negative development evidence, alter retrieval depth and derived queries |
| `skill` | Prefer or deprioritize compatible mechanisms inside a specialist |
| `coordination` | Change the fold instability penalty, follow-up choices and ensemble size |
| `proposer` | Rotate which mutation to try first, compare both resulting descendants and release only the winning update rule |

`auto` uses the active priority order. The supervisor, fit cap, grading logic and policy vocabulary stay fixed. The registry does not edit the checkout. Launch a disposable rehearsal or supply your own protocol.

```bash
python -m benchmarks.system.lab_canary "$work/rehearsal" --jobs 2
python -m rigorml evolve status "$work/rehearsal/synthetic-only"
# The generated plan.json illustrates the protocol. Replace all cases for real transfer.
python -m rigorml evolve run "$work/study" approved-protocol.json --jobs 2 --replay
python -m rigorml evolve status "$work/study"
```

Use [the runnable protocol builder](lab_canary.py) for the exact structure. Each case contains `family`, an absolute `csv` path and a Lab `config`. Add `related` for aliases and derivatives. List development cases in `research` and new evaluation cases in each `cycles` entry with its `level` and `scope`. Set `purpose`, `minimum`, `severe` and a global `max_fits`. Count research once and evaluation twice. The protocol is hashed before work starts. A resumed run with the same registered inputs reuses completed rounds.

- Use `--replay` for known tasks. To enable local promotions, start a new registry on fresh approved cases without that flag. To inherit earlier releases and consumed sources, pass `--parent PREVIOUS_REGISTRY`. Even a rejected comparison consumes its evaluation sources. File hashes, column fingerprints and family aliases catch some copies. Annotate derivatives and check actual independence yourself.
- Within each family, average signed improvements divided by the sum of absolute scores with a floor of 1e-12. Higher is better after orientation. Require five eligible families, no failed or unmatched pair, no family below `-severe` and a lower central 95% endpoint above `minimum` from 4,096 family bootstrap draws. This screening rule cannot guarantee protection from repeated testing across rounds.
- Scopes are `general`, `iid`, `time`, `group` and `text`. A specialized release requires an unchanged out-of-scope comparison. Accepted specialist policies override the general version on matching tasks. Apply with `lab run ... --registry REGISTRY`. Use `evolve rollback REGISTRY VERSION` to append a return to a previous state. Keep externally graded benchmarks outside this learning process.

## Where the design comes from

The fixed evaluation target follows [Karpathy's research loop](https://github.com/karpathy/autoresearch/blob/master/program.md). Separate contexts and explicit grading follow [Anthropic's multi-agent study](https://www.anthropic.com/engineering/multi-agent-research-system) and [agent evaluation guide](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents). [AIDE](https://github.com/WecoAI/aideml) motivates tracking why an experiment was selected. [Auto-sklearn 2.0](https://www.jmlr.org/papers/v23/21-0992.html) motivates task-dependent policies. The [Darwin Gödel Machine](https://github.com/jennyzzt/dgm) illustrates retaining ancestors during recursive search. The [MLE-bench task instructions](https://github.com/openai/mle-bench/blob/main/environment/instructions.txt) inform the separation of permitted task inputs and held results. These sources motivate the experiments. [Observed effects](LAB-RESULTS.md) depend on the actual task and budget.
