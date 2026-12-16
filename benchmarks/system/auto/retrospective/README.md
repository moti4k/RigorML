# What did the blind plans miss?

[Locked plans and measurements](../../../campaign/SCORECARD.md) · [Task and source crosswalk](audit.json) · [Rank overlap](boards.json) · [12 reviewed comparisons](../../../campaign/solutions/contrasts-2431.json) · [New transfer test](../focus/README.md)

**A public top ten can select a completely different set of methods.** In the November fraud contest, the best public rank among the eventual ten finalists was 17. In the airline contest, only four finalists were in the public top ten. The ranking data alone cannot explain this shift.

[A separate forecasting experiment](../blind_series/README.md) goes further by locking the predictions and decision graph before the archive comparison, then testing one change on four other panels.

## Ten locked Kaggle plans

The earlier deadline study used GPT-6.2 Sol with anonymous briefs. The receipt and scorecard checks cover ten independent planning records and ten scoped local evaluations. They do not prove that the later implementations were blind to outside work. None of the ten has a directly comparable official RigorML placement. This is separate from tests of GPT-6.3 Astra.

For this follow-up, we joined each original competition ID to the first ten final ranks in [Meta Kaggle 2431](https://www.kaggle.com/datasets/kaggle/meta-kaggle/versions/2431). We kept non-benchmark teams and required a matching contest forum, linked topic and first message for a method lead. The overlap column counts final top-ten teams also in the public top ten. Empty boards lack usable rank rows in this snapshot. The linked column counts primary posts. Full rank coverage does not mean full implementation access.

| Original task | Local evidence | Overlap | Linked | Decision to test |
|---|---|---:|---:|---|
| 01 · Gemma developer agent | File retrieval on external issues | 1 | 1 | Audit on independent outcomes. File recall alone cannot establish issue resolution. |
| 02 · Fraud | Contest train holdout | 0 | 5 | Compare fitting the stack on difficult rows with a full fit and equal-size sampling. |
| 03 · Expression | External chromosome holdout | 10 | 0 | Keep entire chromosomes out. No verified author mechanism to import. |
| 04 · Robotics | Synthetic occupancy and external clips | — | 0 | Validate the downstream control decision before treating clip accuracy as sufficient. |
| 05 · Developer agent paper | External trace replay | — | 0 | Hold out repositories. Judge agreement does not measure jury preference. |
| 06 · ARC-AGI-2 | Organizer's public examples | 7 | 9 | Compare an independent solution with a continuation at equal generation cost. |
| 07 · ARC-AGI-3 | Public environments | 7 | 6 | Check game outcomes at the deployment concurrency before trimming model memory. |
| 08 · Airlines | Train mirror holdout | 4 | 6 | Score features conditional on a proposed class. Charge all class and ordering passes. |
| 09 · Knee MRI | External single-label task | 7 | 10 | Measure the chance of omitting informative views before changing aggregation. |
| 10 · Kaggriculture | Organizer simulator | 9 | 10 | Change only the demonstrator. Lock map, opponent and game dates. |

The five highest-impact checks have direct audit trails.

* **Selection.** The [seventh-place fraud team](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763685) reports that filtering the model bank looked better on the same OOF table and on public, yet worse under nested selection and on private. The [tenth-place account](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763673) instead changed which rows trained the stack. Our [transfer](../focus/README.md) isolated that distinction and found no advantage over keeping all rows on four datasets.
* **Search budget.** An [ARC-AGI-2 team](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/757425) found that fitting all demonstrations could still leave multiple plausible programs. Test recoveries on fresh cases and count correct answers overturned by a second solver. The [ARC-AGI-3 cache result](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/758386) illustrates why training loss and latency alone are insufficient.
* **Factorization.** The [airline winner](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) compared generating a class after a row with placing the class first. The latter requires comparing class-conditioned likelihoods. Normalize by the same prior and use the same features across branches.
* **Observation coverage.** The [fourth-place MRI report](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/755401) found better results when more windows entered each bag. More windows still could be worse. Keep case identity intact and check whether evidence is seen before attributing a gain to a network block.
* **Demonstrator quality.** The [eighth-place game team](https://www.kaggle.com/competitions/kaggriculture/discussion/754353) reported a large difference after changing the teacher. Its opponents and training date could also have changed. This motivates a controlled test.

## Wunder · final standings versus available methods

Nine of the [displayed public ten](https://wundernn.io/) survived in the [archived final ten](https://github.com/kukhtik/alfa-connectome-research/blob/8304f23ed065b9be17a40fe49ff8b8041bf2275c/appendix/finals_standings.csv#L1-L11). Public positions reflect display order, including rounded ties. The linked final table is an independent archive of the [organizer's board](https://wundernn.io/connectome/finals).

| Final | Team | Public position | Final WP | Method evidence |
|---:|---|---:|---:|---|
| 1 | baselinemax | 2 | .69039 | [Secondary account](https://github.com/kbudhapu/wunder-connectome-writeup/blob/19dc068be4d346ae5c705ee8480d05aae8f6d7b0/technical.md#L327-L330) of a teacher ensemble compressed to one student |
| 2 | blanc | 8 | .68887 | Unknown |
| 3 | Gargantua | 1 | .68834 | Unknown |
| 4 | laol777 | 9 | .68786 | Unknown |
| 5 | GiovanniB | Outside ten | .68779 | Unknown |
| 6 | Order_of_the_Orb | 6 | .68611 | Unknown |
| 7 | air_chair | 3 | .68601 | Unknown |
| 8 | Mech_Korolya_Artura | 7 | .68566 | Unknown |
| 9 | opiumfive | 5 | .68443 | [Result mention](https://github.com/opiumfive/opiumfive) only |
| 10 | musya | 10 | .68357 | [Secondary account](https://github.com/kbudhapu/wunder-connectome-writeup/blob/19dc068be4d346ae5c705ee8480d05aae8f6d7b0/technical.md#L332-L334) of emphasis on scored moments |

Both method attributions trace to the same author. No verified top-ten implementation was located. The [graph archive](../../../campaign/connectome-references.json) also contains eleven entries outside the top ten. In particular, the short look-ahead teacher comes from [rank 49](https://github.com/sunghyunjun/alpha-connectome-solution/blob/37dfebec7be735d48b49fc8dad63295b2ea12aa5/scripts/train.py#L158-L184). We cannot attribute that mechanism to the winner.

**Joint training versus averaging.** The [existing confirmation](../../CONNECTOME.md) held out 300 components. We directly compared the jointly trained student with the equal mean of separately trained students on the same 574,917 marked rows. Both training designs use future information only inside fitting. Joint training gained **0.00630 WP** overall, with fold gains of 0.00449 and 0.00790 and target gains of 0.00661 and 0.00599. A paired bootstrap of components within folds gave [0.00554, 0.00705] across 10,000 draws. This [exploratory contrast](paired.json) uses the previously inspected panels and has no new public score. It does not isolate a causal interaction or reproduce the winner.

### A separate implementation worth testing

The [author's result](https://github.com/marloori/alpha-connectome-solution/blob/6c1c78c3579673beb55f3cbd484a3dde3623b776/README.md) of 0.66757 private falls below the final top-ten cutoff. Their [controlled study](https://github.com/marloori/alpha-connectome-solution/blob/6c1c78c3579673beb55f3cbd484a3dde3623b776/EXPERIMENTS.md#model-study-five-changes-against-the-hawkes-gru-and-a-hazard-head-ensemble) reports +0.0028 WP on validation half B for training-only hazard and jump supervision over three seeds, compared with +0.0031 for distillation. A slow clock and extra event counts each gave roughly zero in a single seed. These are author measurements. The private ensemble score cannot isolate the effect of hazard supervision.

Follow the [label builder](https://github.com/marloori/alpha-connectome-solution/blob/6c1c78c3579673beb55f3cbd484a3dde3623b776/src/data/hazard.py) and [loss](https://github.com/marloori/alpha-connectome-solution/blob/6c1c78c3579673beb55f3cbd484a3dde3623b776/src/training/hazard_module.py). Label the time to change and the signed jump inside each fit sequence. Mask unknown jumps, count only fully observed survival intervals at the right boundary, then slice the sequences into training chunks. Drop the auxiliary heads for inference. Compare the same encoder and compute with jump alone, hazard alone, both and neither. Split before labeling and test that altering the future outside fit cannot change a training label. Inspect per-event and duration-weighted scores separately because long runs contribute more rows.

## Does evidence weighting help recover methods?

We queried each contest title after excluding the corresponding fold of contests from retrieval. Targets are method mentions from at least three represented final positions per contest, excluding cautions. The metric averages recall in ten slots across contests. Each row uses its own targets and pool.

| Snapshot | Contests | Plain | Evidence weighting | Difference in percentage points, 95% paired bootstrap |
|---|---:|---:|---:|---:|
| Original | 336 | 39.58% | 41.16% | +1.58 [0.51, 2.64] |
| Refreshed | 358 | 39.29% | 40.63% | +1.34 [0.20, 2.46] |

On the refreshed snapshot, weighting improved recall on 78 contests, tied on 236 and reduced it on 44. Keep an independent route for ideas outside the shortlist. The panels differ, so the change between rows cannot isolate the effect of catalog growth. Retrieval recall alone cannot establish downstream model quality.

```bash
python -c 'from benchmarks.system.idea_recall import evaluate; print(evaluate()["summary"])'
python -c 'from benchmarks.system.idea_recall import evaluate; print(evaluate(historical=False)["summary"])'
```

## Recheck

Use private copies of the input tables and authorized model statistics. The standings file is the linked final CSV. The last command requires the saved confirmation output described in [the study](../../CONNECTOME.md).

```bash
python -m benchmarks.system.auto.retrospective.boards /path/to/Teams.csv
python -m benchmarks.system.auto.retrospective.audit /path/to/finals_standings.csv
python -m benchmarks.system.auto.retrospective.paired /path/to/confirmation
```

[Rebuild the post checks](../../../campaign/SOLUTIONS.md#refresh-the-competition-sources) with the pinned four-table snapshot. Keep anonymous test plans and earlier evidence separate from all later reading. Any future evaluation of these same competitions must treat this material as exposure.
