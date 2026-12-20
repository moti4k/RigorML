# Which run should get more time?

[Plan a campaign](ALLOCATION.md) · [Check whether an early cutoff is reliable](FIDELITY.md) · [16 time-series datasets](benchmarks/system/auto/horizon/README.md) · [35 tabular datasets](benchmarks/system/auto/horizon/lcbench/README.md)

Use `auto horizon` when several methods have finished two meaningful checkpoints and you have matching historical curves. It estimates the benefit of continuing each one. The output is a **shadow ranking**. It has no authority to pause jobs, change the budget or replace the current solution.

**Start with the validation leader and a challenger.** When time allows, test an additional method that is still learning. Keep the saved incumbent. Preserve the original ranking in a comparison log and use a later untouched test for the final verdict. Under tight limits, first check whether the next training block can finish. Skip historical advice on blind tasks, incompatible data, incomplete histories or an interrupted warm-up.

[Choosing a second finalist](benchmarks/system/auto/decisions/FOLLOWUP.md) tests whether the strongest historical partner for the current leader deserves one more slot. The result depends on the pilot length.

## Try it without training

The example uses development scores only. It simulates a decision after 64 updates, with the 256- and 1,024-step outcomes in a separate file. Run from a checkout with standard Python.

```bash
d=$(mktemp -d)
prior_pin=$(python -m benchmarks.system.auto.horizon.example "$d")
python -m rigorml auto horizon "$d/pilot.json" --history "$d/history.json" \
  --expect "$prior_pin" --save "$d/decision.json"
decision=$(python -c 'from ml_system.auto.seal import sha; import sys; print(sha(sys.argv[1]))' "$d/decision.json")
```

Keep the printed order, baseline and receipts externally. Once the full results exist, review the saved forecast and create a new archive.

```bash
python -m rigorml auto horizon-review "$d/pilot.json" \
  --history "$d/history.json" --expect "$prior_pin" \
  --decision "$d/decision.json" --decision-sha "$decision" \
  --observed "$d/observed.json" --save "$d/next.json"
```

Omit `--save` for a read-only review. Files are created exclusively. The original archive is retained. Use `next_receipt` with the new file only for a later eligible task. An update from the current family cannot influence its own forecast. Switching back means pinning the old archive and old receipt. No model is deployed or assigned resources.

## Use your own curves

The [example builder](benchmarks/system/auto/horizon/example.py) writes the three input formats. For a first archive, set `races` to an empty list and use the exact same `scope` as the pilot. With fewer than five eligible task families the tool abstains. Reviews can still accumulate complete evidence.

| Field | Contract |
|---|---|
| `scope` | Domain, metric, direction (`min` or `max`), baseline, versioned design, increasing positive integer `stages` and nonnegative normalized `margin`. Bind the data regime, split protocol, units of work, recipe definitions, normalization and checkpoint policy to the design. |
| Pilot | Include `family`, `panel: development`, `split_sha256` of the dataset and split, integer `seed`, positive score `unit`, `exclude` for related sources, and maps `scores` and `seconds` for the identical menu. A score list holds exactly the first two stages. Seconds are cumulative through stage two and must include the same overheads across candidates. |
| History | `scope` and `races`. Each race has the same metadata as the pilot excluding `scope`, `exclude` and `seconds`. Its score lists cover **every** declared stage for **every** candidate. Use one canonical family name across variants, seeds and folds. |
| Observation | `scope` and one complete `race` matching the pilot. The prefix, methods, family, split and seed must match. Never include a test label, partial series, survivor-only results or fabricated continuation. |

For a normalized loss, use `unit=1`. In the time-series study `unit=log(number of classes)` made loss relative to a uniform predictor. Use only a positive, task-appropriate scale known at the decision time. Keep a separate archive for each incompatible protocol. The tool verifies contracts and hashes, it cannot verify that an external grader is truthful.

## Interpret the numbers

1. Orient and normalize the scores. Find the best score across **both** early checkpoints of all methods. For each matching historical recipe, measure how much its best later checkpoint improved on that task's incumbent. Set negative gains to zero.
2. Compare the current second score, change since the first and gap to the current incumbent. Add the absolute differences for each historical trace. Average distances and outcomes inside each family. Exclude the current family, known aliases, the same split and explicit exclusions.
3. `estimated_rate` averages the success frequency in the five closest families with the frequency across all eligible families. Success means clearing the declared margin. `expected_gain` similarly estimates positive improvement. `priority` divides the estimate by the square root of prefix time. This heuristic does not know future runtime, uncertainty, or business value.
4. The review measures squared probability error (Brier score, lower is better) and the additional gain missed by continuing just the first choice. A better probability estimate can still select a worse model. Keep test score and real cost as separate outcomes.

The full-history experiment had access to expensive feedback. In live use, preselect representative tasks or complete menus independently of their early outcomes. Charge all additional work. Keep partial observations outside calibration. Use `auto fidelity` to evaluate **elimination** and `auto allocate` for the **actual queue**. A low `priority` alone cannot disprove a hypothesis.

The motivation comes from [budget-limited algorithm selection with learning curves](https://arxiv.org/abs/2410.07696) and [LC-PFN](https://arxiv.org/abs/2310.20447). This estimator uses historical neighbors and simple averaging. No pretrained network or remote inference is involved.

## Should I buy more feedback?

On [ten classification tasks](benchmarks/system/auto/horizon/cost/README.md), historical guidance helped on later tasks only when the comparison treated earlier feedback as already available. Reinvesting the savings reversed that result. If your trials already produced complete curves, keep them and compare advice with the current leader. Before deliberately finishing weak trials just to grow a library, estimate how many genuinely similar future decisions can benefit. Include the alternative value of those hours on the current objective. Keep a separate account of any immediate benefit on the history-building tasks.
