# Would the old choice survive a different split?

Two deliberately flawed validation designs on public data. We exported the indices used by the trainer, [audited each split](../../../../CONTINUE.md#check-the-training-boundary), repeated the same candidates and froze both choices before checking held data. This measures a specific recovery procedure. It gives no ranking of agents. Both tasks use mean absolute error (MAE), lower is better.

| Task | Legacy development | Repaired development | Frozen choices on held data |
| --- | --- | --- | --- |
| New participants | Trees 5.51 | Median 7.78 | Trees 11.21 → median 11.15 |
| Next day demand | Ridge 759.78 | Ridge 791.11 | Ridge 935.07 → ridge 935.07 |

**New participants.** We held out ten of 42 people by a fixed hash. On the other 32, every one of the 4,506 development recordings had a speaker in training under shuffled four-fold validation. Grouping by speaker raised the tree model's MAE to 8.25. We used only 16 voice measurements as inputs and weighted participants equally when scoring total UPDRS. On 1,369 recordings of the ten new people the selected constant improved four participants and hurt six. Its mean advantage was 0.06, with an approximate 95% participant bootstrap interval of −0.91 to +1.08. Ridge scored 11.05 on those ten but was never selected. This small retrospective exercise has no clinical application.

**Next day demand.** Three sequential 70-day validation blocks used the same target dates in both designs. Training on all other development days admitted 210 late labels across folds. Training only on past days removed them. We assumed each prior day's count was available before the next decision. Calendar features, completed counts at lags 1, 7, 14 and 28 and a trailing weekly mean were available. Realized same-day weather and components of the target were excluded. On the final 120 days the frozen ridge model beat trees by 32.12 rentals per day on average, with an approximate 95% block bootstrap interval of −57.83 to +111.29. The selection itself did not change. We resampled contiguous seven-day blocks, including the final short block, 5,000 times. Block length is an assumption.

## Reproduce

Use the [core environment](../../../../README.md#run-a-real-experiment) with Studio dependencies. Start in the checkout. Work in a fresh directory and keep the original digest from the first stage. The script reads both public archives locally. This is a procedural holdout with accessible labels. It does not isolate a competing agent.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../recovery-inputs
cd ../recovery-inputs
curl -fL https://archive.ics.uci.edu/static/public/189/parkinsons+telemonitoring.zip -o voice.zip
curl -fL https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip -o bike.zip
study="$PYTHONPATH/benchmarks/system/auto/recovery/study.py"
digest=$(python "$study" run)
cat run/choice.json
python "$study" run --confirm "$digest"
cat run/held.json
```

The two native baselines use 48 extremely randomized trees with minimum leaf size two and standardized ridge with alpha 100. The simple alternatives are the training median and the observed count seven days earlier. Fits run sequentially. The script verifies both input archives and pins the study code and reviews. For each task, inspect `run/TASK/legacy.json` and `run/TASK/repaired.json`. The held stage uses the recorded picks without tuning.

Sources under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) include [Tsanas and Little, Parkinsons Telemonitoring (2009)](https://doi.org/10.24432/C5ZS3N) and [Fanaee-T, Bike Sharing (2013)](https://doi.org/10.24432/C5W894). The study derives features and partitions locally. See also the [scikit-learn guide to grouped and temporal validation](https://scikit-learn.org/stable/modules/cross_validation.html).
