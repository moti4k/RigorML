# Which experiment deserves the next full run?

[Guide in Russian](README.ru.md) · [Local example](../../../../examples/auto/pilot-table.json) · [Review roles](../../../../TEAM.md) · [Reproduce the study](#replay-or-refit)

**The strongest individual pilot and the best partner for the current model can differ.** Test that distinction when blending is feasible. A bigger search can also make the final selection less reliable. These are optional diagnostics for a single project. They never replace the native evaluator or start a training job.

## Use your own predictions

```sh
python -m rigorml auto shortlist examples/auto/pilot-table.json
python -m rigorml auto refit-choice examples/auto/pilot-table.json examples/auto/refit-table.json
```

1. Decide what can change. If only one model can ship, start with `by_loss`. If a blend can ship, inspect `complementary` and `shortlist`. Keep a strong control. A plausible new architecture may need its own minimum training scale. Keep that experiment separate if the pilot cannot represent it.
2. Use a single development partition or honest out-of-fold predictions. Provide `scope` set to `development`, a `goal`, `metric` (`rmse` or binary `log_loss`), `control` and `split` (`ordered` or `grouped`). Each `rows` entry is an opaque string ID, a string block ID and the target. Each model in `predictions` supplies an aligned numeric vector in that exact order. For binary loss pass probabilities for class 1 strictly inside (0,1). Retain missing cases in a separate coverage report. Never silently drop a different set of cases per model.
3. Put whole dependent observations in one block. The input must already respect the feature clock and label availability. The tool checks lengths, IDs, numeric values and block continuity. It cannot infer whether a model saw a row during training. Ordered blocks must appear in time order. Numbering starts at 1 in order of appearance.
4. Read `gain` as control loss minus challenger loss. Inspect the worst block and rerun the comparison without each block in turn. `largest_harm_share` divides the largest block loss increase by the sum of increases on losing blocks. A sign reversal calls for checking coverage, labels and neighboring blocks. Do not remove difficult rows from the score.
5. The greedy paths try each unused model alone or in a 50/50 prediction blend with one previously admitted model or the control. `complementary` minimizes pooled pilot loss. `shortlist` averages pooled loss and the worst remaining loss after omitting one block. A lower criterion is better. These weights are heuristics. The order includes unpromising options so you can measure what was skipped. It does not imply they all deserve funding. For a large search, run this quadratic comparison on a diverse subset.
6. If the choice may depend on training size, use `refit-choice`. Fit each contender twice on different training histories and predict the **same separate validation rows**. Include permitted blends explicitly as additional columns. The command compares each fit's winner, the smallest mean loss and the smallest worst excess over each fit's own best. Excess ties prefer lower recent loss. Freeze a decision before evaluating a new refit. This checks sensitivity to training history. Different windows can mix sample size and regime changes.

**Optional null check.** Only use `--sign-symmetry` if the blocks are independent and the entire vector of paired block gains has joint sign symmetry under the global null. The flag is rejected for ordered sequences. The test flips each block as a whole, computes the signed sum divided by the Euclidean norm for each challenger, and takes the largest statistic across the declared singles. It uses all sign patterns up to 12 blocks, otherwise 4,095 seeded draws plus the observed statistic. In one [finite null example](controls.py) 9/256 patterns rejected at 5% versus 27/256 for any unadjusted rejection. This checks one null distribution. It gives no individual winner guarantee and excludes post-hoc pairs. For the assumptions behind sign flipping see [Winkler et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/).

## What happened on new task designs?

We ran every branch, including ideas ranked last. There were 12 initial public development tasks and 8 additional tasks selected after inspecting the first results. No claim about training-set novelty or independent agent performance follows. The [first manifest](sources.json) and [additional manifest](additional.json) pin public [Rdatasets](https://github.com/vincentarelbundock/Rdatasets) tables. The repository contains aggregate scores and checksums. Consult the original package descriptions and applicable usage terms for raw data.

| Development set | Slots | By pilot loss | With partners | With partners and block sensitivity | Fixed order | Uniform subsets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial 12 | 1 | 2.95% | 2.95% | 3.80% | 4.07% | 10.57% |
| Initial 12 | 2 | 2.36% | 2.67% | 1.96% | 4.95% | 6.74% |
| Initial 12 | 4 | 1.37% | 1.37% | 1.37% | 1.45% | 3.15% |
| Additional 8 | 1 | 3.29% | 4.62% | 4.62% | 7.73% | 7.51% |
| Additional 8 | 2 | 6.45% | 6.45% | 6.45% | 7.21% | 5.93% |
| Additional 8 | 4 | 3.26% | 6.45% | 6.45% | 7.21% | 5.73% |

Values are **median opportunity loss**. For each task subtract the hindsight best held loss among the 28 permissible singles and pairs from the selected held loss, divide by the held linear control loss, then count each task once. Lower is better. The hindsight winner is only used for diagnosis. Uniform selection averages all subsets of the indicated size before taking the task median. The experiment budget counts challenger slots. Actual CPU costs differ. Every strategy can retain the control.

- At two slots the sensitivity-aware order versus individual pilot loss yielded 2 wins, 9 ties and 1 loss on the first set, then 2 wins, 5 ties and 1 loss. On the additional set it lost to expected random selection on five of eight tasks. A second slot versus one improved one task, left three unchanged and hurt four. Keep simple ordering available.
- For the sensitivity-aware order on the first set at two slots, missing a useful candidate cost 0.90 percentage points on average. Choosing among reachable finalists cost 4.28 points. Computers accounted for much of the second figure. On the additional set those figures were 1.58 and 9.08. Recheck the bottleneck on each task.
- After observing the first set we tested a second full fit on less history. The worst-excess rule helped Computers but hurt Chicago and Sacramento. On the eight new tasks it helped College, hurt biomass and tied six times. Simple averaging of validation losses chose the same models as the worst-excess rule. No automatic promotion.

### How the splits work

The four partitions use about 40/20/20/20 percent of unique units. For unordered rows use a fixed shuffle. Group identical inputs for car prices, restaurant deliveries, computing jobs, heating, Windsor homes, recreation, completed package checks, churn and colleges. Group Sacramento by ZIP code, EPA by car line, California schools by county, 2004 cars by the first word of the model name, biomass by sample, and the traffic panel by state. Split Computers, Chicago, juice purchases, email and annual sales chronologically. Repeated inputs can occur across time or different entities. See `outer_profile.seen_patterns` and `null_rows`. Ordered tasks assume prior labels available by the following partition. These are retrospective splits, with no verified live deployment clock.

Predict M/L runtime vs other classes, gas central heating vs other choices, any trips, Citrus Hill purchase, spam, churn and private college status with log loss. The remaining targets use RMSE, including log1p duration for completed package checks and annual fatalities per 10,000 population. [Study code](study.py) lists the exact columns. Chicago uses [lagged station variables](https://modeldata.tidymodels.org/reference/Chicago.html) and calendar fields without observed future weather. Each model fits numeric imputation, scaling and categorical encoding within its training subset.

Pilot on the first two partitions. Order six challengers against Ridge or logistic regression. The fixed order uses histogram boosting, Extra Trees, quadratic features, neighbors, shallow boosting and random Fourier features. On the first 60% train the full configurations. Select from eligible singles and pairs on the next 20%. Separately fit the three models available under the two-slot sensitivity-aware order on the first 40% at full settings for the training-size comparison. Lock all decisions before refitting on 80% and scoring on the final 20%. The additional eight tasks used separate pilot, decision and assessment receipts from the start. We replayed the initial twelve under the same three-stage procedure after the original two-stage study. Those outcomes had already been seen.

This design draws on [ranking before execution](https://arxiv.org/abs/2610.40488), [selection bias in model evaluation](https://jmlr.org/papers/v11/cawley10a.html) and [minimax regret](https://proceedings.mlr.press/v178/agarwal22b.html). The formulas and results here are local experiments.

## Replay or refit

Offline verification from the repository root needs only Python. Each assessment links to the decision file and pilot through their hashes. The report checks the links, reproduces validation choices and splits the loss into omitted opportunities and selection. Its CPU estimates sum measured fits for the eligible models and final refits. It reports the shared pilot, ranking, training-size diagnostic and exhaustive evaluation costs separately. Fixed and random orders can skip the pilot.

```sh
d=benchmarks/system/auto/shortlist/results
python -m benchmarks.system.auto.shortlist.report "$d/a-pilot.json" "$d/a-decide.json" "$d/a-assess.json" --expect 3ae3d686836e89ba85afb40eadfd42070bb8478f9686ddd34c6f3a63ae6b2c6c
python -m benchmarks.system.auto.shortlist.report "$d/b-pilot.json" "$d/b-decide.json" "$d/b-assess.json" --expect 0b0cd029bb4b4c55f518593bc4560010f29b30ee951e405a8fcd64662d4afcb2
python -m benchmarks.system.auto.shortlist.controls
```

To refit in a fresh directory, use the [ML dependencies](../../../../ml_system/requirements.txt). Only `--download` requests raw data. Remove `--additional` on **all three** commands for the initial set. Timing is recorded so new files have different receipts. The staged process checks consistency and guards against accidental selection on held labels. Anyone with the raw tables can still read them.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d)
m=benchmarks.system.auto.shortlist.study
p=$(python -m "$m" pilot "$d/data" "$d/p.json" --additional --download)
s=$(python -m "$m" decide "$d/data" "$d/s.json" --additional --frozen "$d/p.json" --expect "$p")
a=$(python -m "$m" assess "$d/data" "$d/a.json" --additional --frozen "$d/s.json" --expect "$s")
python -m benchmarks.system.auto.shortlist.report "$d/p.json" "$d/s.json" "$d/a.json" --expect "$a"
```
