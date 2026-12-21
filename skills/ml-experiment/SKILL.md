---
name: ml-experiment
description: Register a controlled ML comparison, record successes and failures, and carry scoped lessons into later experiments.
---

# Keep a reproducible experiment journal

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

Read the project's existing evaluator, journal and lessons before spending a search budget. Reuse its tracker when available. Otherwise append to `experiments/journal.md` and `experiments/lessons.md` in the target project. Keep private datasets, raw traces, credentials, weights and user-specific paths out of public records.

## Register independent proposals

For [Lab](../../benchmarks/system/LAB.md), preserve each branch's observation, hypothesis, implementation, falsifier and supporting source if available. Deduplicate identical implementations and retain both reasons. Record later allocations and their development evidence. Keep first, revised and selected controls identifiable. Report failed attempts, nested searches and additional resources separately from the top-level fit count.

A [paper registration](../../benchmarks/system/PAPERS.md) captures two readings and an unmeasured test. Link its digest to this trial. Record selection costs alongside training costs. After one wave, freeze the proposed lesson and a competing policy before grading the next.

## Turn a discovery into a test

Once the independent proposal is sealed, review `proposals.json` from `python -m rigorml eda scan` via `python -m rigorml ideas rank "task" --proposals PATH`. Freeze one change, the control and a fresh validation plan. Separate missingness from curvature and joint information from the two main effects. Keep rejected trials and the original selection digest.

## Before measurement

Record one short entry per comparison or prespecified batch. Give it an ID and a timestamp.

- Define the decision to change, the mechanism, a competing explanation and the cheapest observable difference between them.
- Pin input versions, features available at prediction, label maturity, unit of independence, metric formula, direction and minimum useful gain. Separate exploration, confirmation and final assessment. List previous exposure to these tasks.
- Save the original solution including code, split and prediction digests, fit scope, actual estimator and a working inference command. Mark a historical replay, retrospective choice or proxy baseline explicitly.
- Specify the challenger, changed factors, all planned variants, data and compute budgets, uncertainty method, deployment limits, adverse slice, rejection rule and stopping condition. If multiple factors change, attribute a result to the complete recipe.
- Cite the source and what it establishes. Record one internally derived test even when the archive suggests several approaches. Preserve blind-task restrictions.

For a supported CSV and a new script use [challenge](../../benchmarks/system/CHALLENGE.md) to create attempt receipts before fitting. For other tasks retain equivalent evidence with the native evaluator. A planning request can end with a hypothesis and missing evidence.

## When evidence arrives

Append measured results or the concrete failure. Report the control and challenger on matched units, signed gain, uncertainty, regimes, elapsed time, memory, cost, failures and which artifact the decision retained. Record failed trials and censored cases in the denominator. Preserve the earlier entry if the plan changes. Separate post-hoc diagnostics from tests that were registered in advance.

| Decision | Matched control | Falsification |
| --- | --- | --- |
| A lag improves a forecast | Last released value at each origin | Shift publication times, purge immature labels and hold out the next regime |
| An event probability is usable | Unadjusted probabilities on the same events | Check Brier, log loss and reliability by event family |
| A short-horizon signal is executable | Lagged signal on the same eligible grid | Compare observable quotes after delay and costs, keeping missing exits visible |
| A new image representation transfers | Same source-group split and crop policy | Leave out one acquisition site and measure performance on small structures |
| A larger adapter helps | Same supported tasks, prompt budget and decoding | Hold out source families and compare inference cost and quality |

For [scoped feedback](../../benchmarks/system/IDEAS.md), keep uncertainty for the paired difference, its units, an advance margin, split digest and report reference. Use `ideas record` once per measured change and save the returned head separately. Preserve invalid runs in the experiment journal. Never turn a runtime failure, unverified claim or test result into a development vote.

## Carry one decision forward

Summarize what changed, applicable populations, conditions where the result reversed, unresolved risks and the next observation that could refute the lesson. Include source IDs and the time boundary. Reuse a lesson as a hypothesis. Opened audit results belong to development for future choices. Return the decision to `ml-iterate` or send an invariant failure to `ml-debug`.

## Revisit a missed mechanism

After a completed solution and its reference graphs have been recorded, use `python -m rigorml reflect register` before preparing a paired panel. Keep the original metric, directions, release clocks, split units and deployment constraints explicit. Recompute the metric inside resamples. Record negative and null transfers alongside gains. A reusable research card needs a source anchor or a falsifiable analogy, the strongest matched control, scope and a failure condition. A general policy change still requires separate evaluation. See [retrospective and prospective runs](../../benchmarks/system/REFLECT.md).

## Save measured evidence

For [Lab Arena](../../benchmarks/system/ARENA.md), keep the decision receipt elsewhere before grading. Preserve the order, cost, forecast hashes and every matched failure. Record paired development trials with `lab arena remember`. Separate evaluation labels and leaderboard observations from training memory. Keep history in observation mode until transfer improves a fresh panel.
