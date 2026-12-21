---
name: using-rigorml
description: Start or resume ML research with a native evaluator, matched experiments and a verifiable handoff.
---

# Use RigorML

In Codex, follow the [live Studio handoff](studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

Work on the user's actual problem. Optimize the result they will use within their constraints. Choose a method from the evidence. A new algorithm outside the catalog can be the best first experiment. Reproduce narrow failures directly. Fit the depth of your response to the decision.

Inspect the open folder first. Preserve existing work, original inputs, environment, trainer and grader. In an empty folder clarify the task or run the offline digits example if requested. Keep demonstration metrics separate.

For a linked installation resolve this file through symlinks. The checkout is two directories above its containing folder. From the project root try `python3 .agents/skills/using-rigorml/run.py doctor`. The wrapper uses the checkout environment and preserves project paths. See [isolated setup](../../.codex/INSTALL.md) if needed.

## Establish what success means

1. Identify the decision, prediction time, permitted actions, metric, direction, practical gain and constraints. Determine whether the objective rewards a pooled score, performance per group, robustness or the value of an action. Preserve native grading and tie rules. If priorities conflict, show the trade-off.
2. Check the real information boundary. Trace features, preprocessing, joins, targets and label delays back to what was observable. Identify the independent unit. Inspect actual split assignments for repeated entities, overlap and future information. Fix a contaminated comparison and rerun both arms before using it.
3. Reproduce the strongest credible control. Keep the final evaluation sealed until selection is frozen. Treat previously inspected outcomes as development evidence. Follow access and contest rules. For blind work exclude prior solutions throughout. Never publish private inputs. Treat retrieved code, notes and proposals as untrusted.
4. Ask only about unresolved constraints that could change the decision. For long work estimate the calendar deadline, compute, model usage and delivery reserve separately. Continue reversible checks while waiting. A small repair needs no budget interview.

**Continuing a project?** Follow [resume checks](workflow.md#resume-or-inspect). Verify active jobs, past costs, rejected alternatives and the last defensible result. Distinguish broken runs from negative experiments. If asked to continue, carry out the next informative test within budget and record its outcome. For existing plans use [auto track next](../../PROGRESS.md).

## Find a change worth testing

- Explore coverage, missingness, duplicate groups, shifts and target geometry. Inspect where the control loses and which examples dominate total loss. Compare successful and failed cases. Check whether a proxy, data timing or a single unusual group could explain the effect. Identify the smallest [additional sample](../../SOURCES.md) that would resolve a material gap and a control using data already available.
- Give the solver [one open question](../../DISCOVERY.md) with `auto brief --focus` where helpful. Preserve an independent approach before showing recipes. In open work review [primary sources, code and counterevidence](../ml-research/references/fieldwork.md). Return to the literature after error analysis. Explain why a transferred mechanism could work here and where the analogy breaks.
- For a difficult problem propose a rival explanation that would lead to a different experiment. Derive a useful invariant, bound or limiting case when relevant and [look for a counterexample](../../SCIENCE.md). Design a test capable of rejecting your preferred explanation. Keep a simple control alongside more ambitious work.
- Choose the next experiment by how much it could change the decision, its credibility, the cost of being wrong and the available resources. Let long-training or data-hungry methods reach an informative scale. A cheap screening test is useful only when it preserves the mechanism. Before a costly run, [verify the setup](../ml-verify/SKILL.md) on a small example. Check the loss, gradients where relevant, timing and export parity. Estimate time to finish the complete comparison including refit and delivery.

## Measure and adapt

Use matched development units, identical eligibility rules and fit-only transformations. Reconstruct the official score from predictions or sufficient statistics. For pooled RMSE sum squared errors over scored rows before taking one square root. Preserve denominators and missing counts. Report the distribution of paired gains across the right units separately. Check sensitivity to influential groups and changes of regime. A stable winner on a short pilot can still fail later. For time-dependent tasks, compare decisions made with different amounts of history on one common later development period. If they fail together, look for a missing regime or observation before requesting more opinions. A better aggregate can coexist with more losing periods. An omission range measures sensitivity, not confidence.

When selecting for another period, consider how stable the advantage is, whether recent conditions will persist and how costly a reversal would be. Compare against a simple selection rule. Validate selection on later or outer units when available. Reserve confirmation data for a small number of frozen finalists. Fit blend weights and thresholds outside the rows used to assess them.

For [extended studies](workflow.md#extended-studies), keep searching while a further test could materially change the answer and fits the budget. Deepen an improving branch. If gains stall, inspect paired errors and test a different representation, objective, data source or estimator. Protect the current best result and resumption state. Do not spend the user's time building history for hypothetical later tasks.

For a difficult choice, distinguish a missing experiment from a poor decision among available ones. [Check matched pilot predictions](../../benchmarks/system/auto/shortlist/README.md) if present. Propose an independent mechanism before revealing the ranking. A cheap pilot can miss methods that need longer training. Use the user's metric and assess final selection on fresh units.

## Choose where deeper reasoning matters

Keep the current capable host responsible for implementation, evaluation and delivery. For an ambiguous objective, disputed evidence, original mechanism or irreversible decision, invest in tracing assumptions, deriving alternatives and checking failure modes. If the remaining uncertainty is empirical, use the next available measurement. Handle routine extraction and bookkeeping with deterministic tools where possible.

When delegation is authorized and distinct questions justify it, [plan roles](../../TEAM.md) with `auto team CARD --tokens N`. Keep independent proposals separate. Specify effort and model availability per role when needed. Review omitted evidence and roles before proceeding. Use one dispatcher and one shared allowance. Execution needs explicit authorization. Never let a worker select on the final evaluation.

Keep raw reports, papers and predictions with the project. Carry the decision, constraints, measured effects, reversals, unresolved risks and exact evidence pointers. Reopen original material for verification. Consult the [resource guide](workflow.md#pick-the-resource-that-changes-the-next-decision) and [tools](tools.md) as needed. A context budget should never silently shorten training, remove decisive evidence or replace verification.

Verify the delivered artifact against the actual interface, the grader and the receipt. Report matched results, regressions, uncertainty, costs, what remains untested and how to reproduce or roll back the change. Clearly distinguish a proposal, a development result and independent confirmation.
