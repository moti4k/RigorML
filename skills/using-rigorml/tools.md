# Choose an optional tool

Run checkout commands from the RigorML repository. Use absolute project paths and keep private outputs in a separate run folder. Use the existing project environment and grader when they fit the request.

| Decision | Useful resource |
| --- | --- |
| A source arrives late or revises old values | [Reconstruct the last visible observation](../../benchmarks/system/auto/receipt/availability/README.md) for each stream. Check missed coverage and premature access separately. |
| Labels arrive late or a second model can finish | [Refit with the true clock or inspect a historical partner](../../benchmarks/system/auto/decisions/FOLLOWUP.md). Compare with the simplest viable control. Keep speculative choices reversible. |
| Reconsider a model as delayed outcomes arrive | [Replay the decision](../../benchmarks/system/auto/decisions/README.md) on ordered development blocks. Preserve the fixed leader and an equal blend. |
| Review a paper or implementation | [ml-research](../ml-research/SKILL.md) and [paper comparisons](../../benchmarks/system/PAPERS.md) |
| Compare competing approaches with permitted access | [ml-competition](../ml-competition/SKILL.md) and [solution paths](../../benchmarks/campaign/SOLUTIONS.md) |
| Plan training or deployment | [ml-plan](../ml-plan/SKILL.md) |
| Inspect assumptions, data flow or a metric | [ml-verify](../ml-verify/SKILL.md) |
| Isolate a failure | [ml-debug](../ml-debug/SKILL.md) |
| Rank hypotheses or record evidence | [ml-iterate](../ml-iterate/SKILL.md) and [ml-experiment](../ml-experiment/SKILL.md) |
| Check trading decisions and execution costs | [ml-trading](../ml-trading/SKILL.md) |

## Find a discriminating comparison

Use [Deep EDA](../../examples/eda/workflow.json) on development observations with the real model's out-of-fold predictions. Investigate error mass, clock changes, duplicate groups and conditional failures. For permitted external research, compare [studies](../../benchmarks/campaign/STUDY.md) or `python -m rigorml methods "public task description" --exclude TARGET_FAMILY --json`. Exclude every alias and check provenance manually.

To measure the contribution of memory, freeze a native idea, then let an independent research branch use [the idea queue](../../benchmarks/system/IDEAS.md). Compare methods on matching units with the actual inference and compute costs. A queue ranking is a reading priority. Validate any change on fresh data before promoting it.

For a costly ensemble, [refit the weights without each contributor](../../OPEN.md#does-a-weak-model-help-the-mixture) before judging a model by its individual score. Lock the full and reduced choices before audit. Use fresh data to confirm pruning.

## Choose a runner

| Situation | Resource |
| --- | --- |
| Decide whether short history is informative | [Forecast checks](../../TIMECHECK.md) for a single regular pair with both levels known at decision time. Test aligned seasonal history and raw input lags before crediting a filter. |
| Custom model or specialized output | Native loop or [forecast exchange](../../OPEN.md) |
| Unattended local CPU task on Linux or macOS, [Windows preview](../../UNATTENDED.md#windows-preview) | [Start, monitor and resume](../../UNATTENDED.md) within an agreed wall cap. Keep retrieval local unless the exact public topic is shareable. Read the verified report before claiming success. |
| Supported local task card | [Automatic projects](../../AUTO.md) with a frozen decision before verification |
| Independent proposals for a single target | [Lab](../../benchmarks/system/LAB.md) or [Arena](../../benchmarks/system/ARENA.md) |
| Decide whether multiple researchers merit their cost | [Compare independent specialists and a solo revision](../../benchmarks/system/auto/roles/README.md) with `auto meter` |
| Run a protected CSV challenge | [Challenge](../../benchmarks/system/CHALLENGE.md) |
| Combine predictions | [Selector study](../../benchmarks/system/auto/OPEN.md), [metric policy](../../benchmarks/system/METRIC-POLICY.md), [calibration](../../benchmarks/system/CALIBRATION.md) |
| Check binary classification fixes | [Repair study](../../benchmarks/system/REPAIR.md) |
| Estimate available resources, running jobs and queue order | [Studio](../../STUDIO.md) |

Check the [adapter](../../GUIDE.md#choose-an-adapter) and `python -m rigorml doctor` for a bundled run. For an unsupported task, use the relevant evaluation unit and interface. For example, isolate families of documents, split forecasts by issue time, or hold out complete queries for ranking. Use the cheapest decisive test when the budget is tight.

For a classification handoff, [check the prediction file and replay the rollback](../../OPEN.md#check-classification-files-and-roll-back-locally). Retain IDs and exact class order. Require the original receipt for a rollback. A local file check cannot authorize submission or deployment.
