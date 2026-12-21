---
name: ml-iterate
description: Rank the next ML experiments from prior results, uncertainty, and deployment constraints.
---

# Choose the next experiment

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

Check your best fixed specialist alongside the original. For independent numeric binary rows use [a resumable search](../../benchmarks/system/LOOPS.md). For complete independent binary waveforms use the protected waveform control. Use `python -m rigorml progress STUDY` before extending a local search. Check repeated effective recipes, identical margins and identical class decisions. Probe choices at fixed budgets without consulting the test set. When a policy appears unchanged, run `python -m rigorml lineage REGISTRY` and check which menus, selected models and predictions actually changed. A repeated ordering of the same trials offers little evidence about new mechanisms. Treat meta-learning as a trial priority until its out-of-family advantage is measured.

Read the latest experiment journal, evaluator, and strongest related controls. Identify what the current evidence rules out and what remains confounded. Check that offline scores, public results, and full-fit diagnostics are being compared on compatible data and metrics.

Give the next few mechanisms a clear order. Keep the rest of the candidate pool available for later evidence. For each, provide the hypothesis, a matched control, one isolated change, the expected result, the alternative explanation, and the cheapest falsifiable check. Prefer tests of data or measurement when a split or metric mismatch could account for the regression. Keep final confirmation independent of configuration search.

Use paired comparisons at the independent unit where appropriate, inspect adverse regimes and sources, and include runtime if it could reverse the shipping choice. Register the comparison before launch. Scale or combine changes only after measuring the individual effects, and record failed as well as successful results.

For independent classification rows evaluated by accuracy, [test an error-driven correction](../../benchmarks/system/REPAIR.md). Count fixes and newly broken cases on the same rows. Always compare the selection procedure against a strong fixed recipe as well as the first attempt. Test lessons on disjoint sources before specializing. A gain caused by a better candidate alone gives weak evidence for the selector.

## Reallocate after each result

Check [pilot reliability](../../FIDELITY.md) before eliminating a method for a poor early score. Compare progress with a matched control at the same budget. Undertraining calls for more steps, unstable ordering for new independent units, missing regimes for additional coverage. Use `after_pilot` for a continuation that needs no early win. Record budget deferrals separately from negative results.

For a [time-limited campaign](../../ALLOCATION.md), take the first feasible item, log actual elapsed time even on failure, and replan against the deadline. Keep empirical estimates, supplied assumptions and uncertain outcomes distinct. Check similar-task support and compare the selected portfolio with a fixed order and cheapest-first. Run historical prioritization as a separately measured challenger until its transfer is supported. Preserve an independent option when priors disagree. Never use final labels to reorder the same study.

When improving RigorML itself, separate model quality, choice of experiments and implementation speed. Freeze the proposed policy before seeing results on disjoint families. Review failed promotions as well as gains and record the next falsifier in the project tracker. See [the two allocator trials](../../benchmarks/system/auto/allocation/README.md).

For a permitted series of comparable tasks, try [forecasting the next block](../../HORIZON.md) in shadow mode. Freeze both the forecast and the current validation leader before observing later scores. Use `auto horizon-review` only on complete development histories. Record extra training to observe weak starters. [Let the baseline spend its savings](../../benchmarks/system/auto/horizon/cost/README.md) on the same goal. Distinguish immediate gains from benefits on later tasks. Treat a more accurate forecast and a better final model as separate outcomes.

If every candidate fails in the same regime, ask whether the representation or decision rule is missing a variable. Propose a program outside the catalog and find a case that separates it from the closest known rule. For suitable numeric regression errors, [test a generated correction](../../DISCOVERY.md) alongside the unchanged model and a same-signal linear ablation. Distinguish originality, different behavior, utility and priority.

## Update priorities from paired results

Use the [idea queue](../../benchmarks/system/IDEAS.md) with the actual domain, oriented metric, baseline version and fit-only descriptors. Call `ideas record` after a paired development comparison. Keep the receipt head, then run `ideas rank --memory … --context …` with the same brief and exclusions. Compare with `--no-prior` if the lead relies on reputation. Preserve mixed and inconclusive results at zero movement. Keep the incumbent until a matched local challenge passes the task-specific replacement rule.

## Check whether the candidate list is the bottleneck

If repeated trials leave the forecasts unchanged, compare an independent model outside the recipe list with the best existing predictions. Use [the forecast exchange](../../OPEN.md) when applicable. Distinguish the effect of adding that model from changing the selector. Test one assumption per contrast. Keep plausible alternatives eligible when evidence is weak and document any extra inference cost. Do not select a new rule after inspecting held-out scores.

## Evaluate which experiment was worth running

Keep the first original proposal independent. Before opening results, record a rival mechanism, expected change in the native metric, a minimum meaningful fit and what outcome would change the next decision. When matched development predictions exist, [compare candidate orders](../../benchmarks/system/auto/shortlist/README.md) with `auto shortlist`. Test plausible slow starters separately. For a single model compare against the simplest individual order. Include partner value only if a blend can ship. Examine a material losing block and its neighbors. Do not select on the final evaluation.

If a method was omitted, check whether a better proposal or a more faithful pilot would have admitted it. If the eventual best option was already reachable, use a separate validation period and consider `auto refit-choice` before expanding the search. With spare development budget, run a predeclared sample of skipped alternatives to estimate missed value. Charge this separately. Preserve failures, comparisons and actual cost. No comparison among these heuristics closes an independent assessment.

## Check the failure before another search

If development errors concentrate on a subgroup, inspect `errors.slices` in [Deep EDA](../../benchmarks/system/DEEP-EDA.md). Require enough independent units and compare the complement. Register the repair on new data. Do not rank the same method higher based on a reused audit partition, nominal association or a synthetic control.

## Learn across tasks

Use a [versioned comparison](../../benchmarks/system/LAB.md#learn-across-tasks) for a change to retrieval, a specialist or the allocation rule. Run both versions with the same budget on fresh source families. Include a different task type as a regression check for a specialist. Preserve the prior version, family exclusions, failures and rollback digest. A replay diagnoses behavior. Only a fresh transfer study can support a release.

## Break a plateau

Inspect out-of-fold errors conditioned on information available at prediction. Compare failure frequency and contribution to the actual metric. Ask whether unexpected skill survives a source holdout, clock perturbation and a negative control. Translate a mechanism from a different domain with an explicit failure condition. A reversal after a seasonal change or a new class of events warrants checking support before a wider sweep. Preserve the first model and log the loss even if the next run changes the guard.

## Decide from predictions

When both models have exported forecasts, compare the same IDs and define the smallest useful gain before opening held scores. In a RigorML checkout, use `python -m rigorml compare --help` for aligned CSVs. Specify an independent resampling unit or explicitly justify IID rows. Keep uncertainty about the test sample separate from sensitivity to seeds. Report the worst group, the number of groups that regressed, and the cost of each run.

Before paying for a larger model, separate representation, fitted weights, mixture, calibration and decision threshold. Change one at a time on aligned predictions. If a binary F1 gain survives a cutoff-only comparison, carry the cutoff with the model and test a different population. For a mixture compare the strongest individual member, a simple mean and the fitted rule. For text and vision keep variants from one original together. In retrieval preserve candidate pools and resample queries. In time series use earlier windows for every choice and retain a later stress period.

For a completed CSV `solve` run, `python -m rigorml diagnose RUN` reads the frozen predictions. Report the valid paired draw count and the smallest useful difference. When the held set contains too few independent units, collect another group or time block. The [worked cases](../../benchmarks/system/DECISION.md) include a failure with a favorable development result. Reusing an opened test to select a new winner makes that test development data.

A stronger input representation can still remove a useful source of disagreement. Compare the changed learner on its own, then the resulting ensemble against one that preserves the original member. On compatible numeric tables, [matched feature tests](../../benchmarks/system/FEATURES.md) use `solve --strategy features` with six fits per fold and six refits. Check the `original` contrast as well as each feature contrast before recommending adoption.

For a log-loss regression, test calibration on its own split before changing the representation. Check each failure's loss contribution. A floor relative to baseline probabilities can help with an explicit worst-case constraint and hurt mean loss. Compare its incremental effect against the same unguarded proposal. For a suspiciously easy task, compare a simple similarity baseline with a source-disjoint split before increasing model capacity.

In a [classification audit](../../benchmarks/system/CALIBRATION.md), check the loss contributions of correct and incorrect reference decisions separately. A smaller mean loss can coexist with more confident mistakes. Report the numerator and denominator at a fixed confidence floor. Assess that tradeoff against the deployment use case.

## Spend another fit only for an observable change

Give each mechanism one trial before spending remaining time on improvement, novelty and cost. Use [Lab Arena](../../benchmarks/system/ARENA.md) to compare the adaptive schedule to a uniform one. Check whether a ranking change affected the selected predictions. If a family prior harms new tasks, disable its influence while keeping the evidence.
