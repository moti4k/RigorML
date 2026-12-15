# Does more history help on the next task?

[How to forecast and review a run](../../../../../HORIZON.md) · [Protocol](PROTOCOL.md) · [Per-task results](audit.json) · [Source project](https://github.com/automl/LCBench) · [Original data](https://doi.org/10.6084/m9.figshare.11662422.v1)

**Updating the archive helped against a frozen archive.** A simple validation ranking still beat the growing archive alone on average. Keeping one place for the current leader was promising but missed the registered uncertainty threshold. No change to default scheduling.

## What we measured

This replay used 70,000 archived training curves from [LCBench](https://github.com/automl/LCBench), by Lucas Zimmer, Marius Lindauer and Frank Hutter, associated with [Auto-PyTorch Tabular](https://arxiv.org/abs/2006.13799). We did not refit these models. The same 2,000 configurations appear on 35 OpenML datasets. Ten datasets supply the initial history. On each of the next 25, split the configurations into 125 menus of 16, let every candidate reach epoch 8 and continue exactly two to 50. Keep the best validation checkpoint among those available. Complete development feedback goes into a separate archive only after choosing for that task. Test results are read by a separate grader after recording the choice receipt.

| Rule | Mean test balanced accuracy | Compared with |
|---|---:|---|
| Rank by validation at epoch 8 | 72.0495% | Reference |
| Frozen history | 71.9971% | First ten tasks only |
| Growing history | 72.0382% | All earlier tasks |
| Validation leader plus frozen history | 72.0671% | Reserve one place |
| Validation leader plus growing history | **72.0967%** | Reserve one place |

- **Growing vs frozen.** Average +0.0411 percentage points. Task wins / ties / losses were 15 / 1 / 9. Paired 97.5% interval [+0.0054, +0.0845] percentage points. Brier error fell from 0.05156 to 0.04693. Growing still trailed Rank by 0.0113 percentage points.
- **Leader plus growing history vs Rank.** Average +0.0472 percentage points, 15 / 0 / 10. The interval [−0.000059, +0.097531] percentage points includes zero. There was a single task order, overlapping histories and only 25 evaluation datasets. Thousands of menus do not create thousands of independent tasks.

## The cost of learning from discarded runs

The 212-epoch selection limit is equal across rules. Actual recorded times vary by configuration. Collecting all future development outcomes on those 25 datasets would cost about 4.20 times the training time used by Growing alone. The shared ten-task startup archive is additional. These cost ratios come from summing stored runtimes, not from timing a new training campaign.

After the primary results, we [replayed](sparse.py) the anchored rule with fewer complete menus. The sample was determined by a hash of the task and menu index before looking at that menu. Only sampled menus added feedback. We charged the remaining 14 runs in each sampled menu, including the final task. This is exploratory evidence on already opened tasks. It is not a second confirmation.

| Menus completed for feedback per task | Mean test balanced accuracy | Total / selected training time |
|---|---:|---:|
| 0 of 125 | 72.0671% | 1.00× |
| 5 of 125 | 72.0705% | 1.13× |
| 25 of 125 | 72.0812% | 1.65× |
| 125 of 125 | 72.0967% | 4.27× |

Compare [sparse outcomes](sparse.json) against the full study. In an ordinary campaign the missing end scores are unknown. Use existing complete trials first. Sample additional feedback only when the future benefit could justify the cost. Keep that expense in the research budget.

## Which benchmark does this count toward?

The [metadata crosswalk](openml.json) records 35 matching OpenML task and dataset names. We queried public task metadata, the associated dataset ID and version, then compared exact task and dataset IDs on 16 December 2026. A dataset can appear with a different task ID and different splits.

| Suite | Matching dataset IDs | Matching task IDs |
|---|---:|---:|
| [OpenML-CC18](https://www.openml.org/api/v1/json/study/99) | 17 | 0 |
| [AMLB classification](https://www.openml.org/api/v1/json/study/271) | 34 | 5 |
| [TabArena v0.1](https://www.openml.org/api/v1/json/study/457) | 0 | 0 |

AMLB and TabArena were public with metadata status `in_preparation` at inspection. These counts imply no official scores. Name changes, recodings and near duplicates may require additional exclusions. OpenML listed two underlying datasets as CC0 and the other 33 as Public or public. The [archive record](https://api.figshare.com/v2/articles/11662422) exposed no explicit license in the API response. Treat the metadata as discovery information only. Check terms before use. This repository includes derived comparisons and references. No raw archive or example-level data is bundled.

## Reproduce

Run the offline summaries from a checkout.

```bash
python -m benchmarks.system.auto.horizon.lcbench.summary
python -m benchmarks.system.auto.horizon.lcbench.coverage
```

To replay the original curves, obtain the pinned `data_2k_lw.zip` from the linked record if allowed. Use a private directory with several GiB of free RAM. The loader reads an approximately 974 MB JSON file. The projection removes test fields before selection. The original file includes test metrics, so isolation is procedural. The offline summaries verify the archived aggregate receipts. Use the commands below to also verify the selection and grading steps.

```bash
d=$(mktemp -d)
m=benchmarks.system.auto.horizon.lcbench
archive=/path/to/data_2k_lw.zip
validation=$(python -m "$m.extract" "$archive" "$d/validation.json")
choices=$(python -m "$m.replay" "$d/validation.json" --expect "$validation" "$d/choices.json")
python -m "$m.grade" "$archive" "$d/choices.json" --expect "$choices" "$d/audit.json"
sample=$(python -m "$m.sparse" "$d/validation.json" "$d/sparse.json")
python -m "$m.sparse" "$d/validation.json" "$d/sparse.json" --archive "$archive" \
  --expect "$sample" --out "$d/sparse-audit.json"
```
