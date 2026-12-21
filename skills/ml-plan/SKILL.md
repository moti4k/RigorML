---
name: ml-plan
description: Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits.
---

# Plan an ML workflow

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

On unfamiliar data, preserve a first idea and ask which observations would invalidate it. Compare a new entity with a familiar entity where both are relevant. Audit a feature's receipt clock and the actual rows used by transforms. Use [development diagnostics](../../DISCOVERY.md#check-what-changes-the-winner) only when their assumptions fit. Prefer a task-specific test for unrepresented risks.

For substantial new studies preserve independent thinking alongside [research](../ml-research/references/fieldwork.md). The solver can pursue its own method immediately. Keep hints separate until the independent idea is recorded. For narrow work reproduce the concrete failure first. Record what a stronger existing model already solves. For missing or thin data compare free, collected, partner and licensed routes on the relevant observation unit. Require an untouched evaluation sample before claiming gains. Never infer permission to purchase or disclose data.

- Define the task contract: target, metric and aggregation, expected deployment behavior, data availability, compute, and limits.
- Inspect existing data, code and baselines. Specify the split unit and fit-only operations. Include chronology and overlap handling when observations are dependent. Keep confirmation data out of tuning.
- Keep the strongest existing control. Use a simple baseline when it helps isolate the mechanism. Sequence experiments at the smallest scale that answers each question, with explicit controls, seeds, resource caps, checkpoints, and promotion or stop criteria.
- Verify versioned API behavior against official docs or the installed implementation. Calculate batch size, update count, and memory estimates from the actual configuration when relevant. State assumptions for estimates.
- Preflight with a tiny end-to-end run. Confirm outputs with the production entry point and metric. Include recovery, reproducibility, and a final deployment performance check.

When comparing search policies, write the comparison into the plan. Besides the original and the selected recipe, include a strong fixed alternative. If studying transfer, reserve new source families and commit the exact mapping from observations to choices before viewing their grades. See the [two-wave study](../../benchmarks/system/REPAIR.md).

[Review missing data](../../SOURCES.md) after error analysis. Propose a local explanation and a small permitted sample, check receipt time, then compare on the same eligible cases. Ask before spending or disclosing data.

## Budget for diagnosis

For tabular tasks choose `iid`, `group` or `time` from the deployment unit. Budget for tests that distinguish the plausible causes of error. Include an additive comparison for interactions. Skip redundant families and reserve confirmation. If the scoring rule is unsupported, use [Deep EDA](../../benchmarks/system/DEEP-EDA.md) as a source of hypotheses and keep the original evaluator decisive.

## Work back from delivery

For a costly competition, production rollout or market study, retrieve existing constraints and ask only about material gaps. Get the cutoff with timezone, active hours, allowed machines and spending, latency target, minimum gain worth pursuing, mandatory comparisons and preferred degree of control. Offer quality within limits as the recommendation for high-stakes optimization. Give the user a fast or manual option. Avoid treating available hardware as an instruction to fill every slot.

Use [campaign allocation](../../ALLOCATION.md) to price independent pilots, a prior-art branch and an original mechanism. Budget research, diagnostics and data work as well as model fits. Measure the final replay and refit early, protect that reserve and revise duration estimates from observed throughput. Show the largest proposal displaced by a costly experiment. Flag an infeasible mandatory set before committing compute. Preserve an alternative outside the library and allow slow starters a real training horizon.

Choose the [minimum informative experiment](../../FIDELITY.md) per mechanism. Separate the cheap correctness check from the quality decision. Preserve rare groups, causal context, and schedule transitions. For a slow starter, [protect the necessary stages](../../ALLOCATION.md#protect-the-first-meaningful-result) as one path and compare realistic hour or day budgets before committing. A correctness check alone is not evidence against quality. Precommit some representative full curves including weak starters to test any proposed ranking shortcut. When [testing a continuation forecast](../../HORIZON.md), estimate the cost of obtaining complete feedback and specify the simpler decision it must improve upon.

## When the same fit can lead to different forecasts

For tabular models with interchangeable features, test a fixed-order repeat and a joint reordering of fit and query columns before spending more compute. [Numeric split checks](../../DISCOVERY.md#check-for-indistinguishable-splits) can expose a tie hidden by the training sample. Follow the actual model under reordering too. If predictions disagree, seek examples breaking the tie inside development. Keep the final labels out of this decision. Compare global out-of-fold blending to any conditional rule and preserve a simple single-model control.

## Value of extra compute

If the user prioritizes quality, keep the strongest baseline and assess higher-cost mechanisms on matched folds. Estimate the additional time, memory, optimizer steps and minimum improvement that matters. Separate deployment latency from training cost. A slow fit can be worthwhile even when inference must stay fast. Before allocating more, check which cheaper trial would be displaced. For built-in [search depth](../../AUTO.md#choose-the-search-depth), budget three additional proposal slots for the ensemble when capacity allows. Preserve a final independent assessment. Another split or seed can be worth more than a wider model. For a custom trainer compare feasible settings on validation quality, use throughput to break close ties, and include the probe cost.

## Reserve independent attempts

For [Lab](../../benchmarks/system/LAB.md) reserve one control and one full attempt per distinct initial proposal. Charge each for all development folds plus a refit. Assign remaining trials only from development evidence. Choose production for a confirmation requirement or contest when an uncertain development win is acceptable. Set this choice, the unit of resampling, exclusion list, gap and decision-time information before accessing confirmation. Reserve an untouched audit population even when the baseline looks weak.

For a controlled study of retrieval, write one new mechanism as an [original proposal](../../examples/ideas/proposals.json) with a failure condition and one controlled change. In another context, give the reader the same fit-only observations and a shuffled `ideas evidence` packet. Freeze both proposals before showing the priority order. Compare them under the same recipe freedom, fit budget, seeds and data access. If the attempts converge, spend the next fit on a different error mechanism.

## Design a comparison that can fail

On an end-to-end job, save the unconstrained first solution before examining outside recipes. Review the development examples it gets wrong. Run [study](../../benchmarks/campaign/STUDY.md) or inspect the report from [challenge](../../benchmarks/system/CHALLENGE.md). Trace every proposed input from observation to release, join, transform and decision. With repeated sessions, include unavailable states, inactive decisions and rejected actions. Reserve an independent check before searching.

Write down one explanation based on the data, a competing mechanism from another field, and a negative control that should destroy only the suspected signal. Prefer the cheapest test that separates them. Verify supported regimes for a switch to a new model. A chronological gap in row count can fail when label lifetimes vary.

## Separate the training and decision budgets

Reserve held labels before testing alternatives. For a classifier, distinguish ranking, calibration and the operating point. For regression, specify the loss scale and how multiple outputs count. For a generative or retrieval pipeline, separate candidate generation from reranking and score against the same requests. Write down what can change after the base predictors are fixed, its search cost and what would justify the extra serving cost.

With a compatible supervised CSV and a three-model budget, [solve](../../benchmarks/system/DECISION.md) can test this layer. Freeze one strategy using the objective, sample dependence and cost of a bad switch. Use `transfer` for a conservative replacement test, `pooled` for a transparent grid control or `resampled` to investigate an unstable choice. A diagnostic does not authorize choosing a strategy from its held score.

When comparing a stronger individual model to an existing blend, retain the original forecasts. Budget a control that adds the new learner without removing the old one. On CSV tasks, [greedy stacking](../../benchmarks/system/STACKING.md) records each vote. Check for all votes going to a single member and for a mismatch between the training objective and deployment metric. Use a matched-cost comparator.

## From research to a testable plan

1. Research the decision before looking at potential predictors. Follow `ml-research` to compare mechanisms, counterexamples and their transfer conditions. Identify the assessment boundary first. Keep solution-blind cases out of retrieval and external reading.
2. For a matching supervised tabular study, consider `python -m rigorml investigate "task" --csv dev.csv --target y --task classification --metric accuracy --k 5 > plan.json` when the checkout is available. Substitute the real task, metric, exclusions and role columns. Review collection, missingness, distributions, repeated sources, drift, target proxies and clocks. Resolve blockers and record what the diagnostics cannot determine.
3. Prioritize a bounded set of changes. Each needs an observation, causal or statistical rationale, matched control, source, resource cost, adverse slice and falsifier. Document the expected direction before training. Log the frozen plan with `ml-experiment`.
4. For supported non-temporal tests, run `python -m rigorml probe --plan plan.json --csv dev.csv --group SOURCE --html report.html` with the same group as the investigation. Use `--iid` only for independent sources. Review every skipped test, both repeats, loss and operational constraints. Temporal work requires a separate rolling evaluation. Confirm a frozen choice on untouched units before promotion. See the [worked example](../../benchmarks/system/INVESTIGATION.md).

## Set the comparison before inspection

Fill the [Arena card](../../examples/arena/card.json) with what is known at prediction time, source family, decision unit and failure cost. Declare the budget, shift risks and practical margin. Choose the gate before seeing the audit. Protect the original pipeline and preserve capacity for replay. Reserve two or more future windows where deployment can drift.
