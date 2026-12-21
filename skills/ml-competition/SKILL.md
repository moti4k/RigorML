---
name: ml-competition
description: Analyze a competition solution, audit its evidence, and turn promising techniques into controlled ML experiments.
---

# Review a competition solution

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

When starting from a contest link, inspect permitted rules, metric, deadlines, data access, sample submission and quota in the user's connected session. Use public task terms only for external search. Check that the local command or download has its own authorized access. Ask for the one missing action if the user must join or accept terms. Save a valid local submission and verify the metric on the correct units. Before a requested upload, verify authorization, account, file digest, duplicates and remaining quota. Record returned ID and score separately from development. For [outside comparisons](../../SCOUT.md), separate verified ranks, unranked code paths and community links.

1. **Recover the task contract.** Record the target, metric and its aggregation, split unit, prediction horizon, inference inputs, and when labels become available. Identify the actual evaluation window before recommending a holdout.
2. **Build an evidence table.** For each material technique, identify what changed, the control, the evaluation population, and the reported result. Cite the source or supplied evidence label. Use `reported`, `inferred`, or `untested` to distinguish evidence from interpretation. Do not treat a leaderboard rank, an ensemble score, or a bundle of changes as an individual ablation.
3. **Record the decision trail.** Capture why an author chose or discarded a method when the source explains it. Include negative results. Mark missing decisions or motivations as unknown. Compare numbers only within equivalent metrics, folds, and conditions.
4. **Audit validity.** Look for future labels, group overlap, whole-table preprocessing, target-derived features, fit/serve differences, test-time updates, and repeated leaderboard or validation selection. For each relevant risk, identify the input and time at which it becomes observable. Check the rules of the destination task before transferring a technique.
5. **Design the smallest useful test.** Specify the strongest relevant control, one change, a frozen grouped or chronological split, metric and aggregation, a prespecified pass/fail criterion, and a failure interpretation. Fit preprocessing and learned blend weights inside the training portion. When appropriate, use paired uncertainty at the independent unit and check adverse regimes, horizons, or sources. Measure deployment constraints on the same candidate.
6. **Prioritize transfer hypotheses.** Explain which data assumptions must hold and what cheap observation could falsify each one. Carry only the strongest mechanisms into the experiment journal using `ml-experiment`. Keep proposed experiments separate from reported or independently reproduced results.

Deliver a concise analysis with source anchors, the strongest supported lessons, open questions, and ranked tests. When asked for structured output, use the requested schema.

When outside evidence is permitted, run `python -m rigorml study --contrasts --contest SLUG` for line-anchored differences between top-ten accounts. Use `study --calls "groupby shift"` or `study --review-sites` with the same exclusions to inspect explicit call chains. Trace suspected leakage to predictors versus label construction. Verify rankings independently of a notebook author's ranking and check whether an idea was only mentioned or actually evaluated.

When learning from an archive, preserve a [first attempt and a second-wave check](../../benchmarks/system/REPAIR.md). Separate leaderboard selection from local grading. Never attribute all gains over a simple starting solution to an agent, a search engine or a single operation in a larger recipe.

Keep author rank, solution placement and effect on a controlled comparison in separate fields. Withhold the competition and related slugs from both retrieval and memory. Run the [priority workflow](../../benchmarks/system/IDEAS.md) only after preserving the original attempt. Report what the top entry tried, any negative result and which parts remain unmeasured.

## Review an archive with several ranks

After any required freeze, run `python -m rigorml solutions --contest SLUG` from the checkout. Compare steps across teams, identify one difference and hold the other steps fixed. A community listing needs verification. A method mention may describe a failed attempt. Use the [source guide](../../benchmarks/campaign/SOLUTIONS.md) for exclusions, exact source lines and controls.

When an archive is available, check coverage before generalizing. Review winners, mid-ranked top-10 teams, and ranks 6–10 when accessible. Count multiple writeups of the same entry once for rank-level conclusions. Preserve failed or discarded approaches and verify material claims against the authors' pages. Use a different competition or later period for transfer tests when possible.

The [offline RigorML system](../../benchmarks/system/README.md) includes archive queries, registered recipes, and a holdout evaluator for supported tasks. Use its benchmark to test whether a change to the experiment policy transfers across problems.

For a prospective competition campaign, freeze the anonymous task contract and proposed tests before opening the target competition's solutions. After the freeze, use code observations as leads and isolate promising changes on fixed development folds. Promote a change only after confirmation on distinct task families. The [campaign runner](../../benchmarks/campaign/README.md) implements source receipts, staged tabular trials and assessment checks.

## Compare against previously unread solutions

Freeze your own approach first. Build a graph of the data, model, validation and inference mechanisms in that approach. Then build corresponding graphs from several ranked submissions with source anchors. Compare mechanisms at the same stage and compare their inputs and dependencies. Classify each promising difference by task assumptions and record a controlled test in the experiment journal. Keep numerical comparisons tied to the exact evaluation population and budget. Use the [mechanism audit guide](references/mechanism-audit.md) to turn ranking, retrieval, multimodal and validation gaps into matched tests.

## Compare notebook plans

When the [local source archive](../../benchmarks/campaign/NOTEBOOKS.md) is available, use `python -m rigorml notebooks --track competitions --direct --edges-only` to find author-linked programs. Filter by method and exclude held tasks. Inspect `--diagram ID`, then `--compare FIRST SECOND`. Verify dependencies in the cited cells. Check whether a rank belongs to the author, a specific competition entry or a writeup. Only an entry's verified rank supports a placement claim.

Use `python -m rigorml effects --direction worse` to include reported failures. Separate selection folds, leaderboard scores, private scores and unknown panels. Carry one transferable intervention into a matched fit-only test. Report untested steps even when they occur in many programs.

## Learn after submitting or grading

1. Keep the independent answer, its predictions or runnable export and its actual score on a named population. Mark prior exposure. Seal with `python -m rigorml reflect seal STUDY own.json --artifact SOLUTION` before reading the matching archive. Retain the returned hash separately.
2. Run `python -m rigorml reflect archive STUDY` for a supported family or `reflect reveal STUDY sources.json` for a curated set. Inspect `reflect diagram STUDY` and the dependency differences in `reflect verify STUDY`. Distinguish shared operators with different inputs, changes absent from your record, and unsupported secondhand reports. An unexplained score gap remains unexplained until tested.
3. Register a matched change before measuring it. Preserve failures and frozen controls. Transfer to unrelated tasks through the research branch only. See the [complete protocol](../../benchmarks/system/REFLECT.md).

## Audit candidate features

Keep hidden labels closed. For development tables use [Deep EDA](../../benchmarks/system/DEEP-EDA.md) with the competition's real split unit. Check each interacting pair against both marginal features. Re-evaluate the selected change under the official metric on a separate fold before promotion. Preserve losses and ties.

## Test the value of the search

Keep source-family exclusions active while drafting the original. Record which ideas actually change the final prediction. Compare against a strong portfolio and multiple random orderings at the same proposal cap. Count a task once across seeds. Preserve losses and the worst failure. See the [paired study](../../benchmarks/system/ARENA.md).
