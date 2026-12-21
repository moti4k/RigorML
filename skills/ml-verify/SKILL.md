---
name: ml-verify
description: Verify ML code, loss math, configurations, evaluation, and inference before expensive runs.
---

# Verify an ML workflow

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

1. Trace data from split through preprocessing, training, scoring, and serving. Check fit scope, target alignment, input availability, state reset, warm-up, and train/serve parity.
2. Derive the units, shapes, bounds, and aggregation of the objective or metric. Test a tiny hand-computable example, edge cases, and gradients when relevant.
3. Check current package versions and the actual signatures, defaults, and config keys. Cite the applicable docs or source. Identify unverified requirements explicitly.
4. For training changes, run a small representative step and inspect finite outputs, gradients, optimizer updates, and checkpoint restore. For streaming, compare common prefixes and step versus batch predictions. For deployment, exercise the exported artifact with its real entry point.
5. Check repeated entities, normalized inputs, augmented copies and high-dimensional targets such as reference pages. Quantify overlap before claiming generalization. Avoid grouping ordinary classification rows by class. Check group disjointness and compute pooled metrics from sufficient statistics. For RMSE, take one square root after pooling squared errors.
6. Verify cached refits against an independent execution when introducing reuse. Require identical training rows, preprocessing, estimator configuration and stochastic state. Compare exported predictions and include failed attempts in the budget. A machine-precision difference between identical predictions counts as a tie.
7. Separate the predictor from its operating point. For binary F1, check the positive class and tie handling. Replay the exported probabilities and compare the selected threshold with 0.50 on the same rows. For log loss, test numerical clipping and probability normalization. For ranking, include ties and a split with no positives. Report undefined cases explicitly.
8. Report each check as passed, failed, or unrun and cite the observed result. Give the smallest fix and the verification needed after it.

For [Lab](../../benchmarks/system/LAB.md), run `python -m rigorml lab verify RUN` against the original environment. Check the row and class order, digest of each draft and the selector's inputs. Confirm that replacing evidence for B leaves A unchanged. Compare exported predictions with their backup and count fallbacks. An audit used to revise a rule is development evidence for the next version.

For a positive scalar temperature, verify class ordering and unchanged top-class predictions on held rows. Compare the same probability mixture before and after scaling. Report the held loss gap and uncertainty separately from the training objective. A paired interval is unavailable when all records belong to one evaluation unit. The [confidence diagnostic](../../benchmarks/system/CALIBRATION.md) explains how to check the arithmetic.

For time series and event data, compare the latest input release to the decision time. Perturb every later row and require earlier feature vectors, predictions and actions to remain unchanged. Purge training labels that mature at or after the next evaluation boundary, including in inner validation. The [challenge clocks](../../benchmarks/system/CHALLENGE.md#delayed-inputs-and-variable-label-maturity) support declared release and resolution times. Inspect censored outcomes, service interruptions and stale states separately. At each fit and selection boundary, change all labels still unavailable then, including earlier rows awaiting publication. Refit and reselect. Check that the chosen model and the first prediction stay unchanged. See the [delayed forecast example](../../benchmarks/system/auto/synthesis/temporal/README.md).

For [paper evidence](../../benchmarks/system/PAPERS.md), report structural checks separately from PDF digest and locator checks. For [classification repairs](../../benchmarks/system/REPAIR.md), recompute corrected minus broken counts, check paired row and class order and verify the committed choice before using its grade.

## Verify a Deep EDA report

Use `python -m rigorml eda verify DIRECTORY --expect RECEIPT` with the original digest stored separately. Confirm the selected policy, unit boundaries, predictor availability and the training masks behind external forecasts. Check `audit.policy` for the retained decision. `audit.attempt` can describe an explicitly rejected alternative. Keep confirmation data outside this run.

## Replay a frozen decision

Use `lab arena verify` with the externally stored receipt, original CSV and environment. Verify that changing the audit targets cannot change the chosen recipe. Check the original, strong starter and selected forecasts. For a time task perturb a later input and compare all earlier outputs. For a ranking task resample whole queries. Record partial or over-budget runs separately.
