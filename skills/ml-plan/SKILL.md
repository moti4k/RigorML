---
name: ml-plan
description: Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits.
---

# Plan an ML workflow

- Define the task contract: target, metric and aggregation, expected deployment behavior, data availability, compute, and limits.
- Inspect existing data, code and baselines. Specify the split unit and fit-only operations. Include chronology and overlap handling when observations are dependent. Keep confirmation data out of tuning.
- Start with a simple baseline. Sequence the smallest experiments that reduce uncertainty, with explicit controls, seeds, resource caps, checkpoints, and promotion or stop criteria.
- Verify versioned API behavior against official docs or the installed implementation. Calculate batch size, update count, and memory estimates from the actual configuration when relevant. State assumptions for estimates.
- Preflight with a tiny end-to-end run. Confirm outputs with the production entry point and metric. Include recovery, reproducibility, and a final deployment performance check.

## From research to a testable plan

1. Research the decision before looking at potential predictors. Follow `ml-research` to compare mechanisms, counterexamples and their transfer conditions. Identify the assessment boundary first. Keep solution-blind cases out of retrieval and external reading.
2. On supervised tabular development data, use `python -m superml investigate "task" --csv dev.csv --target y --task classification --metric accuracy --k 5 > plan.json` when the checkout is available. Substitute the real task, metric, exclusions and role columns. Review collection, missingness, distributions, repeated sources, drift, target proxies and clocks. Resolve blockers and record what the diagnostics cannot determine.
3. Prioritize a bounded set of changes. Each needs an observation, causal or statistical rationale, matched control, source, resource cost, adverse slice and falsifier. Document the expected direction before training. Log the frozen plan with `ml-experiment`.
4. For supported non-temporal tests, run `python -m superml probe --plan plan.json --csv dev.csv --group SOURCE --html report.html` with the same group as the investigation. Use `--iid` only for independent sources. Review every skipped test, both repeats, loss and operational constraints. Temporal work requires a separate rolling evaluation. Confirm a frozen choice on untouched units before promotion. See the [worked example](../../benchmarks/system/INVESTIGATION.md).
