---
name: ml-iterate
description: Rank the next ML experiments from prior results, uncertainty, and deployment constraints.
---

# Choose the next experiment

Read the latest experiment journal, evaluator, and strongest related controls. Identify what the current evidence rules out and what remains confounded. Check that offline scores, public results, and full-fit diagnostics are being compared on compatible data and metrics.

Rank up to three mechanisms. For each, provide the hypothesis, a matched control, one isolated change, the expected result, the alternative explanation, and the cheapest falsifiable check. Prefer tests of data or measurement when a split or metric mismatch could account for the regression. Keep final confirmation independent of configuration search.

Use paired comparisons at the independent unit where appropriate, inspect adverse regimes and sources, and include runtime if it could reverse the shipping choice. Register the comparison before launch. Scale or combine changes only after measuring the individual effects, and record failed as well as successful results.

## Decide from predictions

When both models have exported forecasts, compare the same IDs and define the smallest useful gain before opening held scores. In a SuperML checkout, use `python -m superml compare --help` for aligned CSVs. Specify an independent resampling unit or explicitly justify IID rows. Keep uncertainty about the test sample separate from sensitivity to seeds. Report the worst group, the number of groups that regressed, and the cost of each run.

For a log-loss regression, test calibration on its own split before changing the representation. Check each failure's loss contribution. A floor relative to baseline probabilities can help with an explicit worst-case constraint and hurt mean loss. Compare its incremental effect against the same unguarded proposal. For a suspiciously easy task, compare a simple similarity baseline with a source-disjoint split before increasing model capacity.
