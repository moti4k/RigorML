---
name: ml-debug
description: Diagnose ML failures, regressions, and silent data or configuration errors using discriminating checks.
---

# Diagnose an ML failure

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

Start from the exact error, first failing step, package versions, hardware, and the last working run. Compare data, shapes, dtypes, devices, losses, and configuration against that control. Read versioned official documentation or implementation for framework behavior.

Rank a few hypotheses by evidence and cost to falsify. For each, state the expected observation and an isolated diagnostic. Use a minimal reproducer, a single batch, or a synthetic fixture when possible. For divergence, inspect non-finite inputs, loss components, gradient scales, and update sequence. For memory, identify peak allocation by phase. For quality regressions, check data and scorer parity before tuning.

Apply the narrowest fix supported by the evidence and rerun the failing path. Report the verified effect, residual uncertainty, and any unrun checks. Record learned facts in the experiment journal.

Inspect high-confidence errors and fragile class slices. For a proposed change, count corrected cases, new mistakes and unchanged errors by independent unit. Check for an unintended feature-count increase, extra tuning or data access. Compare with the [observed failures](../../benchmarks/system/REPAIR.md) before attributing a gain to a mechanism.

## Locate a repeatable error

Run `python -m rigorml eda layout` to obtain fold masks for the original pipeline. Fit preprocessing and estimators on each indicated mask. Return one prediction per requested token through `eda scan --predictions`. Read support, excess loss, loss share and direction on later units. A significant association can be useless to a model that already has the signal. Investigate calibration, leakage and distribution shift before adding a specialist. [Forecast contract](../../benchmarks/system/DEEP-EDA.md#bring-your-model)

## When validation wins but deployment loses

Reproduce the exact metric, mask and weights from the same raw predictions. Inspect availability clocks and cohort support before tuning. Decompose the loss by operating state, population share, label maturity and independent source. For each adverse state distinguish fewer eligible examples from a larger conditional error. A signal in a later period becomes a new hypothesis. Preserve the measured loss and reserve a different period for its test. See the [seasonal reversal](../../benchmarks/system/CHALLENGE.md).

## Diagnose the decision

If search did nothing, inspect the [Arena trace](../../benchmarks/system/ARENA.md) in order. Check whether the mechanism was proposed, fitted, distinct, eligible, selected and useful outside selection. Inspect the fallback reason and missing evidence. Never turn a failed host request into a successful agent comparison.
