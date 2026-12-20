# Which change actually helped the forecast?

[Run on your data](#run-on-your-data) · [Measured results and input hashes](boost.json) · [Replay script](../../../examples/research/boost_development.py) · [Research guide](../../../RESEARCH.md)

For a fixed deadline, start with the information available then. If a new measurement looks useful, price the delay and score it against the earlier forecast **on identical remaining targets**. For tabular data, change the encoding separately from the learner and count how often the answer flips across splits.

These are 13 development runs on eight previously examined UCI datasets. Short and long windows overlap. The later experiments respond to observed failures. They can suggest a test on a new problem. They cannot establish a general winner.

## Forecasting from a single cutoff

Each midnight, issue all 24 predictions together. A historical example has one row per lead, with the same cutoff for every lead. Only earlier complete training horizons are eligible. Missing observations keep their grid positions and contribute no label. HGB denotes scikit-learn histogram gradient boosting.

| Last 64 days, pooled hourly RMSE ↓ | Hours scored | Seasonal median | Ridge | HGB level | HGB residual | ½ Ridge + ½ HGB | Past-weighted blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Washington bike rentals](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | 1,496 | 116.50 | 92.77 | 87.53 | 87.99 | 88.84 | 88.28 |
| [Seoul bike rentals](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) | 1,536 | 605.11 | 496.25 | 475.20 | 482.24 | 472.58 | 474.50 |
| [Appliance energy](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | 1,536 | 444.86 | 413.81 | 419.30 | 408.44 | 405.84 | 411.10 |

**Why the blend helped on energy.** The equal blend beat each component on 40 of 64 days in separate paired counts. Removing any one day kept its RMSE advantage over HGB between 7.87 and 15.57. For leads 1–6, HGB alone scored 67.09 versus 77.73 for the blend. For leads 13–24, HGB scored 476.39, Ridge 467.32 and the blend 459.32. A lead-specific rule is worth a later test. Selecting those boundaries on these errors would be optimistic. A fitted weight based only on previously resolved horizons did worse here.

**A promising short screen reversed.** The first screen used eight issue dates nine days apart. In Seoul, learning the error of the seasonal median beat predicting the level on six days, 669.58 versus 690.03 pooled. Over all 64 days including those eight, it won 30 and lost 34. In Washington, one early screen day had just one observed hour. Keep denominators beside scores.

| Eight dates, hourly RMSE ↓ | HGB level / residual | CatBoost level / residual | LightGBM level / residual |
| --- | ---: | ---: | ---: |
| Washington | 93.62 / 97.05 | 95.79 / 96.68 | 93.76 / 98.47 |
| Seoul | 690.03 / 669.58 | 666.80 / 693.29 | 696.24 / 689.08 |
| Appliances | 486.07 / 461.48 | 451.17 / 444.27 | 472.61 / 455.37 |

Features include periodic positions, matching hours one and two days earlier, three weekly matches and their median, latest reading, recent median, and summaries of seasonal errors over 12 hours. The residual learner adds its prediction back to the median. A further variant damped the recent mean error by absolute net error divided by summed absolute errors. HGB around this adjusted baseline lost to direct HGB on all three long windows. Ridge uses fit-only median imputation, standardization and penalty 10. The past blend uses constrained least squares on resolved blocks with one average block of shrinkage toward equal weights.

### Does waiting one hour help?

In Seoul, nine days with at least one outage account for 55.2% of full-day HGB squared error. The archive's service flag was used only for this retrospective diagnosis. Assume the first hour's actual count arrives immediately. Give all four methods the same observed targets from hours 2–24.

| Remaining hours, pooled RMSE ↓ | Rows | Earlier HGB truncated | Refit on remaining leads | Refit + first count | Scale earlier HGB on a zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seoul | 1,472 | 482.07 | 473.16 | 351.15 | 350.01 |
| Washington | 1,433 | 89.09 | 88.93 | 88.86 | 89.09 |
| Appliances | 1,472 | 428.23 | 426.07 | 427.72 | 428.23 |

The refits share historical training rows. Adding the first measurement improved 47 of 64 Seoul days against the refit. The simpler rule leaves predictions alone unless the first observation is exactly zero. Among fully observed prior days starting at zero, count days with any subsequent demand. Multiply by `(active + 1) / (days + 1)`. With no support or a missing first measurement, keep the old forecast.

That rule improved eight days, tied 55 and hurt one. On October 6, 2018 service resumed after seven inactive hours. Scaling increased that day's RMSE from about 435 to 950. The rule changed nothing on the other two archives. One Washington day had no remaining labels. Exclude it from this comparison only. A 01:00 update cannot replace a required 00:00 decision. For an earlier deadline investigate timestamped maintenance announcements, including cancellations, and delayed telemetry.

## Tabular classification and regression

Four folds. Lower is better within each row. Grouped splits keep exact predictor duplicates together. Forward splits use the first half of distinct ticks for initial training. Identical times stay together. The final column averages native model probabilities or numeric predictions before scoring.

| Data and split | Metric | Alphabetic codes, HGB | Native HGB | CatBoost | LightGBM | Native mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Car](https://archive.ics.uci.edu/dataset/19/car+evaluation), grouped | Log loss | .03811 | .03990 | .28113 | .08075 | .11184 |
| [Bank](https://archive.ics.uci.edu/dataset/222/bank+marketing), grouped | Log loss | .28726 | .28392 | .29229 | .28439 | .28501 |
| Bank, forward by record | Log loss | .45731 | .49591 | .45855 | .50038 | .47385 |
| [Wine](https://archive.ics.uci.edu/dataset/186/wine+quality), grouped | RMSE | .69169 | .69169 | .69779 | .69273 | .69024 |
| [Power plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant), grouped | RMSE | — | 3.71869 | 3.99307 | 3.70872 | 3.76694 |
| [Garments](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees), forward by day | RMSE | .16062 | .16190 | .15596 | .16189 | .15765 |

**Domain structure.** The Car labels come from a hierarchical decision model. Explicit orders for price, maintenance, doors, capacity, luggage and safety reduced HGB log loss to .03360. This beat native HGB on three folds and remained ahead after dropping any fold. A fixed shuffle gave .04660. Only apply a domain order when its meaning is known before inspecting labels. Increasing CatBoost's internal one-hot threshold to 255 improved all four Car folds (.18977 pooled) but hurt all four Garments folds. The latter uses calendar, department, team, planned productivity and standard time, assuming these are known when planning.

**Availability.** Bank excludes call duration. In the first forward fit, `poutcome` was entirely missing in the CSV and later appeared on 1,056 rows. The first scoring block also had 4,220 rows with unseen month values. Grouped and forward evaluation score different rows. Their numerical gap cannot measure the causal effect of drift. In the fourth block, the positive rate reached 44.6% against 7.0% over earlier training records.

### Change the prior or get labels sooner?

Hold the same 22,605 Bank rows fixed. Assume all labels arrive at each block boundary. With 16 blocks the learner gets feedback sooner and retrains four times as often. The archive provides row order for this exercise. It does not establish real arrival times.

| Pooled log loss ↓ | Four blocks | Four + recent prior | Sixteen blocks | Sixteen + recent prior |
| --- | ---: | ---: | ---: | ---: |
| Class frequencies alone | .56054 | .50885 | .53673 | .45336 |
| HGB | .49591 | .45636 | .43751 | .42100 |
| CatBoost | .45855 | .43181 | .44266 | .42908 |
| LightGBM | .50038 | .46096 | .44122 | .43321 |

Multiply each class probability by the ratio of recent to full training frequency, then normalize. Both frequencies have one pseudocount per class. Recent means the last 5,652 training positions. Only past labels are used. HGB improved in 11 of 16 blocks. CatBoost improved in two of four at the slower cadence. All learners and diagnostics together took 9.27 versus 37.77 seconds in these two runs. First check whether faster feedback is possible. If labels arrive late, use a purged evaluator.

## Why these controls

- [Rolling-origin evaluation](https://otexts.com/fpp3/tscv.html) motivates the prefix cutoff and lead-specific errors. The [M5 runner-up repository](https://github.com/matthiasanderer/m5-accuracy-competition) separates components at different aggregation levels. These single series have no store hierarchy. We tested level versus residual and kept the issue time fixed. [Rank stability in M5](https://arxiv.org/abs/2108.03588) motivates checking sensitivity to evaluation design. Omitting one block here recomputes scores only, with no refitting. It is not a confidence interval.
- [Tree inductive biases](https://arxiv.org/abs/2207.08815) motivate checking the geometry created by an encoding. The [CatBoost paper](https://arxiv.org/abs/1706.09516) discusses prediction shift and ordered statistics. [Internal one-hot encoding](https://catboost.ai/docs/en/features/categorical-features) disables categorical statistics on the affected features. [LightGBM](https://lightgbm.readthedocs.io/en/v4.6.0/Advanced-Topics.html) needs category codes with explicit semantics. The implementation uses fit-local contiguous codes and maps unseen levels to missing.
- [Lipton, Wang and Smola](https://proceedings.mlr.press/v80/lipton18a.html) describe label shift under stable class-conditional inputs. The recent-prior adjustment is a lagged heuristic using observed past labels. Bank provides no guarantee of that assumption. A change in the relationship between features and outcomes can defeat this adjustment.

## Run on your data

Use a **development-only** CSV. The command consumes the tail of the supplied file. Keep any sealed evaluation data elsewhere. From a configured checkout run

```bash
python -m rigorml auto boost-study dev.csv study.json > report.json
```

An hourly single-series card for a 24-hour commitment looks like this.

```json
{"task":"series","time":"timestamp","step_seconds":3600,"target":"demand","period":24,"cycle":7,"horizon":24,"folds":8,"stride":24,"delay":0,"engines":["hist"]}
```

Supply an increasing regular grid. Use an explicit row with a blank value for a missed observation. The final horizon ends at the final row. Align that row with the intended decision clock. Delay is the number of unavailable trailing ticks. Use `"refresh":true` only for immediately observed, nonnegative demand with a full period horizon. Its answer lives under `after_first`.

A forward classification card can test recent feedback.

```json
{"task":"classification","target":"converted","features":["channel","visits"],"categorical":["channel"],"time":"day","folds":4,"recent_ticks":14,"engines":["hist","catboost","lightgbm"]}
```

The initial fit must contain all classes and the requested recent window. Numeric times are ordered as numbers. For entity splits replace `time` with `groups` and remove `recent_ticks`. For regression use `"task":"regression"` and remove `recent_ticks`. Each declared category may have up to 255 training levels. Optional `orders` maps every categorical column to a complete list of strings in domain order. Use this table route only when earlier labels have resolved by the next block. Neither the file nor the reported scores authorize promotion.

Read `comparisons` for wins, ties, losses and the pooled score change relative to the named control. Negative favors the method. If `omitted_change` crosses zero, dropping a block can reverse the decision. For series inspect `by_lead` and `missing`. For tables inspect `unseen` and `empty_fit`. The planner suggests this study for table and forecast cards without changing the project's evaluator.

### Compare across machines

For table tasks, save the first report and add `--match-splits first.json` to the next `boost-study` call. Before fitting it checks the ordered CSV digest, task, target, split keys and every training and validation row digest. A legacy report without digests cannot certify the split. [Why matching fold sizes was insufficient](reasoning/HARDWARE.md).

### Reproduce these development results

The table above predates portable group tie breaking. For the historical implementation use [319a4ce](https://github.com/moti4k/RigorML/tree/319a4ce) in a separate checkout. Its group assignments can depend on the machine. The current grouped procedure can give different scores. Regenerate both sides of any new comparison together.

Python 3.12, NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.7.2. The optional engines were CatBoost 1.2.8 and LightGBM 4.6.0. Use the original UCI CSV exports from `https://archive.ics.uci.edu/static/public/{id}/data.csv` as `{id}.csv`. Check the input hashes in [boost.json](boost.json). The script reads only local files.

```bash
python -m examples.research.boost_development /path/to/uci /path/to/new-results \
  275 560 374 long275 long560 long374 19 186 294 597 222 2220 frequent
```

`2220` and `frequent` reuse `222.csv`. The long panels end December 31, 2012, November 30, 2018 and May 26, 2016 respectively. Timestamps are nominal archive hours on a regular grid, without a timezone conversion. Appliance totals require six ten-minute readings. Tree settings use seed 83, 100 iterations and learning rate .07, with 15 leaves for HGB and LightGBM or depth 5 for CatBoost. This fixes iteration counts across different implementations, with unequal runtimes and capacities. Each process used one CPU. Summed time inside fold loops was 160.24 seconds on the final replay. Earlier exploratory runs, imports and I/O are excluded. There was no independent evaluation or agent comparison.
