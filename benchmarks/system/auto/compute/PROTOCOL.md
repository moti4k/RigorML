# CPU-capped transfer study

Freeze the [twenty-table manifest](data.json), adapters and rules before measuring final outcomes. Use seed 181 as primary and 739 as a repeat. These are additional public [PMLB](https://github.com/EpistasisLab/pmlb) tasks outside the earlier 38 tables. They may be familiar to model authors. Use the existing 60/20/20 split by distinct predictor vector after removing football outcome fields and the vowel split and speaker identifiers. Reject a case with fewer than 24 development units before registering the panel. This excluded analcatdata_dmft after removing its end measurement. Replace it with xd6. This is static classification. Speaker, time and other population shifts would need different tests.

## Resource contract

Give every arm four single-thread CPU seconds per task and seed, including input parsing, transformations, training, allocation, prediction and writing the result. Exclude imports, the common construction of masked files and the final grader. Run each arm in a fresh Linux process, restricted to one CPU with one thread per numerical library. Bind the four arms for a split to the same core sequentially. Rotate their order deterministically. Record CPU and elapsed seconds separately. A common ceiling allows early finishes. It does not impose equal spend.

Use an OS profiling timer and an explicit CPU check before accepting a result. A timeout uses the empirical class distribution of the fit rows, counts as a failure and stays in the score table. Unexpected worker exceptions prevent grading the entire panel. Report retries and reasons. Keep a separate all-completed comparison whenever an arm times out. Hash the entire forecast panel before opening any audit labels.

## Comparisons

- **Arena 1.8.0** uses the tagged discovery and adaptive decision functions in contest mode with five trial slots and no agent. Its original scheduling heuristics also consider wall time.
- **Previous** uses the four fixed fits and independent selector from [699f9c9](https://github.com/moti4k/RigorML/commit/699f9c9). In addition, track logistic regression alone, histogram boosting alone, the original bootstrap mixture and a convex stack of these four forecasts.
- **FLAML** uses the four allowed learner families from the [prior comparison](../history/comparator/PROTOCOL.md), a provided validation set and no retraining. Allow up to 512 iterations. Stop requesting work at 80% of remaining CPU seconds expressed as a wall budget. The outer CPU limit still applies.
- **Hybrid** first fits the same four models. Spend the remainder on FLAML with the same time rule, using the first half of development units for search. Keep the second half for learning nonnegative stacking weights. Compare against identical allocation on just the four local models on that same second half. Also track the embedded external forecast and picking the best single forecast from the same five. No adaptive choice between these diagnostics. If less than 0.25 CPU seconds remain for the external search, keep the local stack and record the omission.

The new mixture minimizes log loss on development rows with a sum-of-squares penalty divided by twice the number of development units. Equal development predictions share a coefficient. No audit data determine the mixture or the stopping point. Floor each component probability at 10⁻⁶ and renormalize for this comparison. The independent single-model and alternative selector diagnostics reuse fits and incur the full parent charge.

## Decision

Primary contrast is hybrid versus standalone FLAML. Per table compute the reference log loss minus challenger loss divided by the greater loss. Treat two zeros as a tie. Give each table one vote. Use 10,000 paired family resamples with seed 42. For win counts only, treat absolute loss differences up to 10⁻¹² as ties. Track raw scores, mean, median, worst regressions and timeouts. Separately report the previous and tagged versions and the effect of adding the external candidate. Repeated splits of a table are dependent.

Leave the current default in place unless both the primary and repeat intervals are strictly positive, there are no hybrid timeouts and the added candidate has a positive mean effect in both splits. Other contrasts are exploratory. This is an evaluation of fixed policies on small tables, with no live coding agents or leaderboard comparison.
