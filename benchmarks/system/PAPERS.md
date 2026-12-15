# Reading papers to make decisions

[Home](../../README.md) · [34 paper records](../../ml_system/papers.json) · [Classification trial](REPAIR.md) · [Market study](CROSSING.md)

A literature review has a concrete output here. It should tell the agent which **comparison would change the next decision**. A claim about contemporaneous explanatory power does not establish a predictive edge after a delay. A stronger transformer in one comparison may have received more tuning opportunities. Write down what can transfer and what needs another measurement.

```bash
python -m rigorml papers --audit
python -m rigorml papers series
python -m rigorml papers symbolic
python -m rigorml papers 1011.6402 --json
python -m rigorml papers --pdf-dir private-pdfs --audit
```

The default audit checks structure and linked readings. Add `--pdf-dir` to match each local `ID.pdf` against its SHA-256 digest and check two brief locators on the specified PDF pages with Poppler's `pdftotext -layout`. The original audit covered 22 PDFs and 44 locators. The [scientific extension](../../SCIENCE.md) separately checked 12 more PDFs and 24 locators, with page-level checks for each new topic. A digest verifies the file. A locator verifies that the passage is present. Neither verifies the interpretation. The readings are human-readable summaries, not scores for RigorML. Papers are linked and not redistributed.

## Four passes

1. **Recover the precise claim.** Identify observation time, population, outcome, independent unit, subject of comparison and selection budget. Read the protocol, tables and appendices. Check if claims apply to deployment, interpolation or a proxy.
2. **Look for a different explanation.** Examine ablations, label timing, failed settings, preprocessing, uncertainty and evidence that disagrees. Read the paired paper even if it is from a different domain. Pairing signals a question, not necessarily a conflict.
3. **Translate the mechanism.** Identify one observable difference from the current solution. Register an executable control, intervention, metric, independent split, budget and stop condition. Under a blind protocol preserve the initial attempt before reading task-specific answers.
4. **Try to invalidate the lesson.** Run the same unit-level comparison, preserve regressions, and test the selection rule on fresh sources. Keep paper claims, proposed mechanisms, development observations and final comparisons separate.

### From research to a test

Save this proposed transfer as `trial.json`. All nine fields are required.

```json
{
  "observation": "The linear model fails on shifted motifs.",
  "control": "Level contrasts at fixed feature count",
  "candidate": "Allocate half of the same feature count to differences",
  "evaluation_unit": "Held recording source",
  "availability": "A complete waveform is available before classification.",
  "metric": "Mean per-source accuracy and paired corrections",
  "budget": "Two fits per fold on three outer folds",
  "failure_condition": "Reject if performance falls on the noise-heavy sources.",
  "independent_check": "Freeze the recipe before opening two new device groups."
}
```

```bash
python -m rigorml papers 2102.00457 --register trial.json --out registered.json
```

This creates one immutable-by-default record with the proposed experiment, two readings and status `unmeasured`. Save its printed digest independently. Use the existing [experiment workflow](../../skills/ml-experiment/SKILL.md) and [reflection protocol](REFLECT.md) to record the actual outcome. The equal-width test above is a proposal for a follow-up. The published waveforms trial allowed the feature count to grow.

## Where to start

| Topic argument | Decision to challenge |
|---|---|
| `series` | Can a local pattern move in time, and is differencing useful at fixed width? |
| `table` | Does an interaction model earn its tuning cost? |
| `forecast` | What did a competitive naive forecast know at the same origin? |
| `trading` | Does a pre-decision signal survive delay, crossing and uncertain liquidity? |
| `probability` | Can calibration improve proper scores without changing decisions? |
| `evaluation` | Which observations, transforms and labels might cross a split? |
| `retrieval` | Was evidence missing from the shortlist or lost in the middle? |
| `agents` | Does feedback beat equal-cost restarts and an independent checker? |
| `competition` | Can the actual exported artifact pass a held-out grader? |
| `text` | Can short phrases or adapters compete at the same resource budget? |
| `vision` | Do label-preserving augmentations still work on held sources? |
| `optimization` | Are optimizer, schedule and regularized parameters isolated? |

Use `--catalog another.json` to supply a compatible reviewed collection. Include both sides of each pairing. The CLI operates locally, opens no links and never runs code from an article.
