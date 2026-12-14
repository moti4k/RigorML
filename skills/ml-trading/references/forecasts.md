# Evaluate a language model in financial research

## Pick the job first

- **Extraction.** Require the original document, released-at timestamp, reporting period, units, signs and line references. Compare deterministic parsing on held issuers. Reconstruct totals before trusting a model's summary. Finance document benchmarks do not measure returns.
- **Research.** Ask for a mechanism and negative control using only development material. Freeze the resulting code in an independent evaluator. Limit the number of strategies and revisions. Keep failed ideas in the denominator of search.
- **Probability.** Use a fixed event, horizon and outcome. Score all eligible decisions with mean squared probability error (Brier for one binary outcome). Compare against a simultaneous market probability, simple rule and constant prior available then. Check calibration, sharpness and action coverage. A win is not the same target as a positive net return.
- **Risk review.** Vary the review while freezing evidence, action mapping and constraints. Test whether more conservative actions simply reduce exposure. Measure which vetoes prevented loss and which skipped gains.

## Assemble isolated packets

1. Assign one forecast origin per context. Anonymize names, dates, unique prices and identifiers where feasible. Include only data received before the decision. For retrieval, snapshot the source, publication and revision times and query against that vintage. A search engine date filter alone is inadequate.
2. Log requested and served model if observable, provider, reasoning setting, tool policy, schema, cost and latency, including errors and retries. Reject unapproved fallback. Mark an unverifiable serving version unknown. Closed weights and post-training updates limit claims even after a published knowledge cutoff.
3. Check direct versus review on the same rows. Separate extra compute from role structure with an equal-budget control. Re-run the same packet before varying order or names to isolate sampling noise. Never show earlier evaluation labels in later prompts unless they have matured and the protocol permits this. No model should compute or overwrite its own official score.
4. Use negative controls. Compare identifiers only, anonymized inputs, shifted release time, lag-only predictors and random portfolios matched within date and sector. If the unique identifier alone works before cutoff, prioritize an actual forward test. A different result after both a row reversal and a fresh sample is combined sensitivity.
5. Freeze the probability-to-action policy in advance. Treat a missed deadline, invalid prediction or unavailable data using a declared policy and count it. Report Brier on all scored opportunities separately from the economics of selected actions. Measure marginal profit after inference and execution at feasible arrival times.

For a replay of a historical model request, distinguish re-scoring archived outputs from independent fresh sampling. C91 in RigorML uses the former for deterministic verification. The scored model request has no live brokerage path.

Use the [factor attribution](https://arxiv.org/abs/2611.19530), [reasoning cost](https://arxiv.org/abs/2609.30705) and [time-to-close](https://arxiv.org/abs/2604.04220) studies as protocol ideas. Their results describe their own models and dates.
