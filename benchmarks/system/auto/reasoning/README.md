# Which decisions benefit from more reasoning?

[Team settings](../../../../TEAM.md) · [Task packets](design.json) · [Individual replies](receipts.json) · [Scoring code](score.py) · [CPU and GPU study](HARDWARE.md)

**All 11 completed calls missed both bike forecasting decisions.** In Seoul every call chose a correction to a seasonal median. It had the lowest error in the first eight days and survived removing any single day. On the other 56 days its RMSE was 433.36, compared with 397.70 for an equal blend of Ridge and histogram boosting. Agreement between models gave no warning of the 8.97% gap.

Use deterministic checks for arithmetic. Spend reasoning on explanations that suggest distinct tests. When every explanation relies on the same short observation window, investigate whether it covers the conditions that matter.

## What we measured

Twelve single Codex calls, one per configuration. Each received the same eight previously explored development tasks and produced 24 coded answers. Tools, web, training and delegation were disabled. This exercise measures a bounded choice among fitted methods. It cannot rank agents on solving whole ML problems.

- **Pooled** counts correct leaders on visible blocks. Recompute the metric from scored rows, squaring block RMSE before pooling.
- **Omission** counts correct answers about whether deleting any one visible block changes the leader.
- **Next** counts best choices on the unshown development blocks. The control always picks the visible leader.
- **Excess** is the primary outcome. For each task compute `100 × (loss of chosen method / lowest loss on unshown blocks − 1)` and average the eight percentages. Smaller is better. Each task counts once. An oracle that always picked the best method would get zero.

| Model | Effort | Guide | Pooled | Omission | Next | Excess ↓ | Seconds | Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Visible leader | — | — | 8 | 8 | 5 | 1.602% | — | — |
| gpt-6-luna | high | short | 8 | 7 | 4 | 1.700% | 46.24 | 14,968 |
| gpt-6-luna | high | full | 8 | 8 | 4 | 1.604% | 56.12 | 16,278 |
| gpt-6.2-sol | high | short | 8 | 8 | 6 | 1.407% | 95.80 | 19,372 |
| gpt-6.2-sol | high | full | 8 | 8 | 6 | 1.449% | 77.48 | 19,202 |
| gpt-6.3-astra | high | short | 8 | 8 | 6 | 1.407% | 93.35 | 15,492 |
| gpt-6.3-astra | high | full | 8 | 8 | 6 | 1.449% | 129.24 | 16,948 |
| gpt-6.3-astra | xhigh | short | 8 | 8 | 6 | 1.449% | 158.40 | 17,684 |
| gpt-6.3-astra | xhigh | full | 8 | 8 | 6 | 1.449% | 209.05 | 19,447 |
| gpt-6.3-astra | max | short | 8 | 8 | 6 | 1.407% | 373.82 | 23,582 |
| gpt-6.3-astra | max | full | — | — | — | timeout | 420.03 | unknown |
| gpt-6.3-astra | ultra | short | 8 | 8 | 5 | 1.802% | 320.80 | 21,566 |
| gpt-6.3-astra | ultra | full | 8 | 8 | 6 | 1.407% | 398.63 | 24,917 |

## What changed

- With the same guide, Sol High and Astra High made identical transfer choices. Luna High was fastest and found the best next method four times. The control found it five times.
- On the detailed guide, Astra High and XHigh made identical choices. Ultra changed one decision and decreased mean excess by 0.042 percentage points in about 3.08 times the wall time of High. The short-guide Max call matched High in about four times the wall time. These observations come from individual calls.
- Across the five completed guide pairs, switching from short to full improved 3 choices, left 33 unchanged and worsened 4. The same eight cases recur. These are paired observations with substantial dependence. Guide content and length changed together. There is no reliable general winner.
- Across 11 completed calls the returned usage counters total 209,456 input plus output tokens, including cached input and counting reasoning within output only once. The timed-out call has unknown usage. No retry, zero-cost assumption or imputed quality. Calls ran in shuffled pairs with a 420-second per-call limit. Shared compute and service load can affect timing. This limit applied only to the probe.

### More days or more reasoning?

After seeing the Seoul error, we ran a **secondary retrospective check** on the three 64-day series. Each prefix picks its pooled leader using only the first 8, 16 or 32 days. All decisions are scored on the same final 32 days within each series. This changes the evaluation period compared with the table above.

| Series | 8 days | 16 days | 32 days | Best on final 32 |
|---|---|---|---|---|
| Bike counts A | Seasonal correction +2.12% | Ridge +21.20% | Ridge +21.20% | Histogram |
| Appliance energy | Blend +0.00% | Seasonal correction +2.50% | Seasonal correction +2.50% | Blend |
| Bike counts B, Seoul | Seasonal correction +8.44% | Histogram +6.40% | Histogram +6.40% | Ridge |

**Which block deserves inspection?** In the first eight days of Bike A, the second day contributed 11 of 156 rows (7.05%) and 72.82% of the leader's total squared error. It also explained 51.54% of the absolute block differences in squared error between the leader and runner-up. For appliances, the second day made up 63.12% of the leader's loss while favoring its rival. Neither observation establishes what caused the errors.

More days changed the choice but helped on only one series. The 16- and 32-day Ridge decisions on the first series survived all single omissions. Before a costly trial, inspect errors by calendar and availability regime, then test the explanation on another development period. The last column uses hindsight. It cannot be used to select and then independently confirm a recipe.

## Audit offline

```bash
python -m benchmarks.system.auto.reasoning.score
python -m benchmarks.system.auto.reasoning.depth
python -m unittest benchmarks.system.tests.test_reasoning_replay
```

The replay checks prompt digests, shown answers, omission sensitivity, [remaining block losses](remaining.json), [answer keys](labels.json) and costs. Paired contrasts report wins, ties, losses, changes per case, elapsed ratios and token differences. These commands do not call any service.

The cases come from previously generated [UCI development reports](../BOOST.md#reproduce-these-development-results). In order they are `long275`, `long374`, `long560`, `frequent`, `186`, `19`, `294` and `597`. The first four expose eight blocks, the others three. Model labels were permuted per case with a fixed seed of 851. The inputs include a method key and six-decimal losses. The remaining blocks were withheld from each request. Earlier research had already exposed these tasks to the project. This is a development check with no independent exam or team comparison.

The order, questions, guides, answers and scoring rule were fixed locally before dispatch. [Short](short.txt) reproduces the [134040f entry guide](https://github.com/moti4k/RigorML/blob/134040f/skills/using-rigorml/SKILL.md) at 555 tokens. [Full](full.txt) is the detailed 1,304-token draft used in the test. The [older guide](https://github.com/moti4k/RigorML/blob/319a4ce/skills/using-rigorml/SKILL.md) had 1,694 tokens. The revised 1,391-token [entry guide](../../../../skills/using-rigorml/SKILL.md) restores explicit preflight verification and adds the common-period check. Neither the older guide nor the revised version was a third measured arm. Counts use `o200k_base` on file contents alone, separate from actual call usage.
