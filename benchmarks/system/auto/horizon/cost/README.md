# Who pays for complete learning curves?

**The answer changed with the accounting.** On five transfer tasks a leader plus a historical forecast beat an early ranking when historical curves were already available. When the alternative could reinvest the time saved during history collection, it matched or beat the history policy on every transfer task. This small panel does not justify a default change.

[Protocol before training](https://github.com/moti4k/RigorML/blob/03ca9eb/benchmarks/system/auto/horizon/cost/PROTOCOL.md) · [Frozen choices before grading](https://github.com/moti4k/RigorML/blob/ed32173/benchmarks/system/auto/horizon/cost/decisions.json) · [Scores](results.json) · [Measured curves](curves.json)

## Outer test log loss

Smaller is better. Each task contributes the mean of three outer folds. The leaderboard is outside this experiment.

| Transfer task | Leader + history | Rank with savings | Rank with same later allowance |
| --- | ---: | ---: | ---: |
| Polish companies | 0.174425 | 0.171095 | 0.174425 |
| Seismic bumps | 0.215737 | 0.214120 | 0.214120 |
| Student outcomes | 0.620004 | 0.620004 | 0.628261 |
| Taiwan companies | 0.089648 | 0.089452 | 0.089452 |
| Website classification | 0.310039 | 0.310039 | 0.316798 |
| **Mean** | **0.281971** | **0.280942** | **0.284611** |
| Completed continuations | 25 | 78 | 28 |

Charging feedback saved Rank 7.238 CPU seconds on the first five tasks. Reinvesting those savings changed the comparison on the next five. The common cold-start cap was 22.524 CPU seconds across ten tasks. The history policy used 22.524 and Rank used 18.847. Unused time was left over after completing the available options. Rank with the same later allowance had no savings to spend. It is the secondary comparison when the archive already exists.

The first five tasks also mattered. Completing all models improved one early result on coupon acceptance. Test log loss over those five averaged 0.389300 with full training versus 0.390869 for Rank. Counting all ten gives 0.335635 versus 0.335905, slightly favoring full history. That first improvement occurred **before** historical advice was available. Distinguish the return from a more thorough current search from the return on future knowledge.

## Limits

This is a replay of measured CPU charges, with actual training of all 180 trajectories and 540 checkpoints. Actual collection cost exceeds a single policy's spend. The simulator charges an incomplete last block without awarding a prediction. Preprocessing, fitting, validation and policy calculations count. Imports, file transfers, independent test scoring and simulation bookkeeping do not. Savings are fungible in this experiment. A real deadline or a different device can prevent such reuse.

Only the first five tasks contributed history. All three folds from each of the later five were excluded throughout. Name and ID checks against LCBench and earlier TabRepo metadata cannot rule out every alias. The two bankruptcy tasks are related. Class imbalance, one seed, a single order, small tree ensembles and measured CPU noise limit transfer. These are aggregate ML diagnostics on historical public data, with no operational or individual decisions. No official TabArena score.

## Reproduce

See the ten [OpenML records, UCI credits, source DOIs and digests](inputs.json) in [suite 457](https://www.openml.org/api/v1/json/study/457). All ten OpenML records listed CC BY 4.0. Follow the [data preparation instructions](../../synthesis/README.md#provenance-and-reproduction) for these task IDs. Use only data you may access. No raw records or per-row predictions are included.

```bash
run=$(mktemp -d)
python -m benchmarks.system.auto.horizon.cost.curves RAW "$run/fits" > "$run/training"
python -m benchmarks.system.auto.horizon.cost.replay "$run/fits/curves.json" "$run/plan.json" \
  --expect "$(tail -1 "$run/training")" > "$run/receipt"
python -m benchmarks.system.auto.horizon.cost.grade RAW "$run/fits" "$run/plan.json" \
  "$run/scores.json" --expect "$(cat "$run/receipt")"
```

Record the decision receipt separately before grading. Timings and therefore choices can change. Run `python -m unittest benchmarks.system.tests.test_feedback_cost` for a deterministic public replay with the observed CPU times, without raw inputs. Both macOS and Linux reproduced the same grades from the original frozen predictions.
