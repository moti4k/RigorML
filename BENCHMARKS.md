# RigorML benchmarks

[Delayed observations and a second finalist](benchmarks/system/auto/decisions/FOLLOWUP.md) · Hourly refits across three series, paired continuation on 19 familiar training splits and a cross-host GRU checkpoint.

[When to switch models](benchmarks/system/auto/decisions/README.md) · Delayed labels, 192 forecast origins and a rejected blending rule. Replay each decision from block scores.

[Residual directions](benchmarks/system/auto/directions/README.md) · Two panels, 28 tasks. The initial advantage did not hold up consistently against matched alternatives. [Finding related terms](benchmarks/system/auto/frontier/README.md) measures title completion separately.

[Choose an evaluation](benchmarks/system/auto/PANELS.md) · [Refit classifiers in AMLB](benchmarks/system/auto/amlb_local/README.md) · [Replay 96,213 model-fold results](benchmarks/system/auto/tabular_replay/README.md)

[Task-specific signals and equation search](benchmarks/system/auto/synthesis/README.md) · Six public tasks across 18 outer splits. The larger menu reduced mean relative RMSE by 0.95% against a three-option control. Always applying the deepest custom search raised it by 0.19%. No benchmark rank or agent comparison.

[Continuing an experiment](benchmarks/system/auto/horizon/README.md) · Four policies on 16 additional time-series tasks and a [feedback study](benchmarks/system/auto/horizon/lcbench/README.md) on 35 OpenML datasets. Compare current rank, a frozen history and updates after each completed task. A [ten-task CPU study](benchmarks/system/auto/horizon/cost/README.md) charges for feedback and lets the baseline spend its savings. Both policies remain experimental.

[Codex reasoning effort and guide length](benchmarks/system/auto/reasoning/README.md) · Twelve single-call attempts on eight existing tasks. Includes the timeout, contrasts by case and a replay of longer pilots on three time series. [CPU and GPU allocation](benchmarks/system/auto/reasoning/HARDWARE.md) covers a separate cross-machine comparison.

[Context, selection and time shift](benchmarks/system/auto/STUDIES.md) · Four Codex programs on 30 archive datasets, nine independent approaches to weekly risk and a controlled transfer to three more assets. See the negative results and grouped intervals alongside the improvements.

[Studio studies](benchmarks/system/studio/README.md) · [Search budgets](benchmarks/system/studio/budget.json) · [Transfer](benchmarks/system/studio/rounds.json) · [Market windows](benchmarks/system/studio/participation.json) · [Conditional direction](benchmarks/system/studio/results.json)

We tested search limits of 1, 4 and 8 across 32 layouts of 18 familiar datasets. For each larger budget we counted **1 win, 17 ties and 0 losses** against one trial. A tie means at most 0.5 symmetric points in either direction, after averaging within a task. On a separate forecast of 11,520 scheduled windows, a three-feature logistic model scored 0.37871 log loss, lower than the development winner’s 0.38639. The experiment measured activity and side. [Read the protocol and limitations](benchmarks/system/studio/README.md).

In an earlier 96 runs on the same public datasets, four adaptive trials beat one on one task, tied on 16 and lost on one. Development history changed the trial sequence on 9 of 32 layouts and left all final losses unchanged. A separate two-week forecast study reports conditional direction on observed events. Neither exercise gives a competition rank.

Each comparison below links to the predictions or decisions behind it. The offline reports in 1.6.2 use the original scores and data splits. The [source history](SOURCE_SNAPSHOT.json) records the imported plugin.

[Home](README.md) · [Lab Arena](#lab-arena) · [Feature selection](#deep-eda) · [Choosing methods](#choosing-methods) · [Longer search](#longer-search) · [Agent reviews](#agent-reviews) · [Model search](#model-search) · [MLE-bench](#mle-bench) · [Reproduce](#reproduce)

**Which question are you trying to answer?** Reviews measure what an agent recommends. Model comparisons measure predictions on the same held rows. MLE-bench pilots compare task scores against frozen reference boards. Each has a different denominator.

The [original comparison](benchmarks/release/comparisons.json) and [seventh reference panel](benchmarks/release/documents-c82.json) are separate records. Use `python -m rigorml benchmarks` to recompute the review totals, model comparisons and task medians from the local files. The [full verification](#reproduce) also checks 28 external files.

## Lab Arena

[Compare models](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html) · [All results and reproduction](benchmarks/system/arena16/README.md) · [Try your own task](benchmarks/system/ARENA.md)

<details>
<summary>Preview the report</summary>

[![Model comparison by task](assets/lab-arena.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html)

</details>

Four studies cover 60 public-data tasks and 108 split-level evaluations. They answer different questions. Twelve pilot tasks informed the design. These are small local comparisons, with no official competition ranking.

| Controlled comparison | Tasks | Wins / ties / losses |
|---|---:|---:|
| Guarded search vs strong portfolio | 30 | 6 / 24 / 0 |
| Guarded search vs Deep EDA 1.5 on supported tasks | 29 | 18 / 7 / 4 |
| Guarded search vs randomized order | 30 | 4 / 23 / 3 |
| Pilot history vs no history | 30 | 0 / 28 / 2 |
| Codex council vs direct Codex, one bounded proposal each | 30 | 3 / 25 / 2 |
| Arena vs a separately authored Codex program | 6 | 2 / 0 / 4 |
| Arena vs Codex running Lab 1.5 | 6 | 3 / 1 / 2 |
| Same five-trial cap, with vs without the new specialist | 12 | 6 / 6 / 0 |

The tie band is ±0.5 points of symmetric loss reduction. The main comparison averaged +3.36 points (paired task bootstrap 95% interval +0.56 to +7.97) with a median of zero. New domain operators followed the authored comparison. On twelve further tasks the median change was +6.60 points. Two smooth regression tasks drive much of the mean. Hosts, prompts and compute differed between authored solutions and bounded choices. No result supports unconditional superiority or a comparison to a full-hour autonomous run.

Run `python -m benchmarks.system.arena16.summary` and `python -m benchmarks.system.arena16.followup` to verify the archived comparisons. The [market sensitivity test](benchmarks/system/ARENA.md#execution-sensitivity) is separate from task counts.

## Deep EDA

[Compare feature selection on 62 datasets](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) · [Study design, controls and replay](benchmarks/system/DEEP-EDA.md#what-changed-on-62-datasets) · [Frozen choices](benchmarks/system/deep15/freeze.json)

<details>
<summary>Preview the report</summary>

[![Feature selection across 62 datasets](assets/deep-eda-study.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html)

</details>

The study compares feature selection with a fixed logistic or ridge model. Each task contributes the mean of two relative reductions in audit log loss or RMSE. The data were previously used in development.

| Selection | Mean | Median | Better | Tied | Worse |
|---|---:|---:|---:|---:|---:|
| Random field per family with eligibility checks | 2.91% | 0.00% | 19 | 42 | 1 |
| Guarded | 6.54% | 0.00% | 25 | 35 | 2 |
| Explore | 9.68% | 3.51% | 48 | 3 | 11 |

Against a random representative with the same check budget, screening out-of-fold errors added an average of **3.63 percentage points** of loss reduction. The guarded policy made 45 changes across 124 splits. Explore made 100, with a larger worst loss increase of 11.50%. The [known-answer controls](benchmarks/system/DEEP-EDA.md#known-answer-checks) include false leads under pure noise.

## Choosing methods

[Compare experiment choices](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-experiment-selection.html) · [Methods and reproducible commands](benchmarks/system/IDEAS.md)

<details>
<summary>Preview the report</summary>

[![Comparing sources for the next experiment](assets/idea-report.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-experiment-selection.html)

</details>

| Study | Finding | Limit |
|---|---|---|
| 336 competition titles | Placement raised mean recall of mentioned methods in ten suggestions from 39.58% to 41.16%. | Source discovery. Author reputation remains untested. |
| 16 classification tasks with a restricted menu | Free design averaged 86.77% balanced accuracy. The menu with priority hints averaged 82.17%. | Design freedom differed. |
| 16 other classification tasks with equal choice | Raw history reached 89.17%, ordered history 89.15% and independent design 88.89%. | Single proposals and one outer split per dataset. |
| Three-fold challenges on that second panel | Guided and unguided challenges averaged 89.061% and 89.056%. | Their final scores tied on 15 of 16 tasks. |
| [Eight regression tasks](benchmarks/system/IDEAS.md#regression--reading-the-actual-catalogue) | Independent design reached 0.49098 relative RMSE. Reading sources after checking the target reached 0.49107. Lower is better. | These are interpolation tests. |

## Longer search

[Compare trial budgets](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-trial-budget.html) · [Full study, controls and limits](benchmarks/system/LOOPS.md) · [Receipts](benchmarks/system/loops)

| Question | Observation | Decision |
|---|---|---|
| Do more trials help? | Four high-dimensional panels averaged 84.84% at 1 trial and 87.81% at 16. Two regressed from 8 to 16. | Precommit budgets and protect the first solution. |
| What if a domain baseline is strong? | On five waveform tasks a fixed specialist scored 88.10%. A 16-trial generic search scored 76.17%. The path with an extra specialist scored 89.14%. | Test the specialist early. |
| Can past tasks pick a method? | Across 36 archive tasks the learned pick averaged 77.97% accuracy. A fixed recipe reached 78.01%. | Use recommendations to prioritize trials. |
| Does the recursive process help? | Three of twenty paired tests changed predictions. All three improved under a coordination update. The lower bound missed the required margin. | Keep the prior policy and test on new families. |

These measurements use different populations. The first two rows use mean balanced accuracy. Waveforms are complete observations, so the results tell us nothing about forecasting unseen suffixes. A separate [FLAML reference](benchmarks/system/LOOPS.md#high-dimensional-classification) averaged 87.29% on the four high-dimensional tasks. It used the same maximum trial count with different estimators and compute.

## Does adapting to development errors improve accuracy?

[100 classification tasks](benchmarks/system/REPAIR.md) gave 62 wins, 33 ties and 5 losses against the initial linear model. Against stronger fixed alternatives the tally was 27 / 49 / 24. A specialized policy lost by 0.53 percentage points on 36 additional tasks. The agent comparisons below use a different experimental design.

[Six short-horizon market rules](benchmarks/system/CROSSING.md) were measured against delayed crossing and abstention on recorded BTCUSDT quotes. Every active rule lost at an assumed 0.5 basis points per side on the later files at 250 ms.

Download the [portable HTML report](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-retesting.html) or rebuild it with `python -m benchmarks.release.field_report report.html`. It includes per-task results, adjustable cost assumptions, a second trading study with paired exits and all 22 reading notes.

## Does better retrieval improve predictions?

A separate [vocabulary test](benchmarks/system/auto/literature_growth/README.md) measured related terms on twelve collections. Fusion recovered 176 of 815 hidden terms on the second panel versus 144 for the smaller bank. It failed the worst-collection criterion. Use the prediction studies below to assess downstream value.

The [catalogue reader](benchmarks/system/READERS.md) found the annotated ID in the top five for 50 of 50 Russian prompts. The saved dense fusion run found 31. In a separate three-task comparison, the final predictions matched exactly under both full and lightweight review. The [conditional fill study](benchmarks/system/FLOW.md) reports a small gain with an uncertain final interval. The [retrospective protocol](benchmarks/system/REFLECT.md) retains the unsuccessful tests as well.

## Agent reviews

[Historical review archive](https://github.com/moti4k/RigorML/blob/v1.2.0/BENCHMARKS.md#agent-reviews) · [Planning study](benchmarks/system/SKILL-CHOICE.md) · [Evaluation protocol](benchmarks/kaggle/README.md)

Historical recommendation studies used their own prompts, budgets and available evidence. Their preserved records include wins, ties and losses. A good recommendation score alone cannot establish predictive performance. The latest release evaluates concrete changes to predictions. It has no new matched host-agent trial.

## How to investigate a change

| Question | Check |
|---|---|
| Did two branches generate genuinely different experiments? | Trace [Lab decisions](benchmarks/system/LAB.md) through candidate sets and predictions. |
| Did the result survive a change of source? | The [five-source allocation study](benchmarks/system/LAB-WAVE.md) had two wins, one tie and two losses. |
| Does the control survive an inconclusive trial? | Inspect the [protected predictor](benchmarks/system/CHALLENGE.md) and its backup. |
| Did a feature group add useful information? | Compare [matched numeric features](benchmarks/system/FEATURES.md) and check [probability calibration](benchmarks/system/CALIBRATION.md). |
| Does an ensemble earn its extra cost? | Check [fixed-budget combination](benchmarks/system/STACKING.md) and [time-sensitive validation](benchmarks/system/ORIGINS.md). |

## Model search

Each comparison uses the same held population and metric for both arms. A win is any positive difference in the correct direction at stored precision. Win counts do not measure statistical significance. Two seeds on each dataset share a task definition.

| Comparison | Datasets × seeds | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| Neutral search vs regularized linear model | 7 × 2 | 13 | 0 | 1 |
| Neutral search vs FLAML 2.3.6 | 5 × 2 | 5 | 0 | 5 |
| Guided vs neutral search | 7 × 2 | 6 | 2 | 6 |

The panel covers Titanic, House Prices, Amazon Employee Access, Bike Sharing, SMS Spam, Spaceship Titanic and Disaster Tweets. FLAML ran on the five non-text tasks. It searched for up to 30 seconds or 40 iterations. Each RigorML policy screened at most four candidates and advanced three to cross-validation. Search costs differ. Neutral beat FLAML twice on House Prices and twice on Amazon. FLAML beat neutral twice on Bike Sharing and twice on Spaceship Titanic. Titanic split by seed. [Per-task metrics and intervals](benchmarks/system/RESULTS.md#earlier-seven-dataset-benchmark) · [Raw scores](benchmarks/system/results.json)

**Decision.** Neutral remains the default in `fit`. A targeted Spaceship feature bundle merits a local check. The [promotion test](benchmarks/system/promotion-result.json) and [option-order sensitivity study](benchmarks/system/SKILL-CHOICE.md) give insufficient evidence for globally preferring guided selection.

**Time series.** Across eight evaluation origins on ETTh1 and ETTh2, a 48-hour forecast using daily and weekly structure reduced mean scaled error from 1.0117 to 0.8741. The [daily transfer study](benchmarks/system/ORIGINS.md) and [execution study](benchmarks/system/TEMPORAL.md) include negative findings. The forecasting results establish no live trading return.

### Probability classification

In [C80 and C81](benchmarks/system/PROBABILITIES.md), sharing two deterministic full refits per task reduced the work on two reused MLE-bench populations from 24 to 16 estimator fits with all 36 forecast files unchanged. On Spooky the three selected losses were 0.35925, 0.35488 and 0.35531 against 0.40848 from raw logistic. Leaf included one loss of 0.36408 against 0.06297. The joint transfer criterion failed.

On six further panels, raw logistic lost to the guarded model five times and tied once. The same models without the guard achieved lower average loss on those five panels. The two news panels come from the same corpus. Neither study changes the six-task comparison below.

## MLE-bench

**RigorML has no official agent leaderboard position.** Seven Lite tasks have local research runs, each with seeds 41, 42 and 43. Fifteen Lite, 38 Medium and 15 High tasks remain unmeasured. Four tasks crossed a medal threshold on every run. The same held split is reused within each task and some seeds produced identical predictions.

### Where each score falls

The numbers in the three seed columns are **hypothetical insertion positions** in the archived score tables used by MLE-bench. The reference column counts existing teams. The benchmark can use a reconstructed holdout that differs from Kaggle's original test set. No competition entry or medal was awarded.

| Task | Median score | Reference teams | Seed 41 | Seed 42 | Seed 43 | Threshold in all runs |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Insults](benchmarks/campaign/MLE-BENCH.md#detecting-insults-in-social-commentary) · AUC ↑ | .89858 | 50 | 1 | 1 | 1 | Gold |
| [NOMAD](benchmarks/campaign/MLE-BENCH.md#nomad-2018-periodic-descriptors) · mean RMSLE ↓ | .05747 | 879 | 18–19 | 25 | 18–19 | Silver |
| [Pizza](benchmarks/campaign/PIZZA.md) · AUC ↑ | .69676 | 462 | 91 | 91 | 91 | Bronze |
| [Spooky](benchmarks/campaign/MLE-BENCH.md#spooky-author-identification-paper-transfer) · log loss ↓ | .40848 | 1,242 | 694 | 584 | 584 | Below bronze |
| [Leaf](benchmarks/campaign/MLE-BENCH.md#leaf-classification-descriptor-transfer) · log loss ↓ | .06297 | 1,596 | 682 | 682 | 682 | Below bronze |
| [Cactus](benchmarks/campaign/MLE-BENCH.md#aerial-cactus-identification) · AUC ↑ | .99884 | 1,221 | 631 | 597 | 660 | Below bronze |
| [Documents](benchmarks/campaign/DOCUMENTS.md) · RMSE ↓ | .02497 | 162 | 24 | 23 | 20 | Silver, template overlap |

Position equals one plus the count of strictly better reference scores. Ties span every possible insertion slot at the recorded precision. Rounded board values can limit resolution. For example, 17 reference scores beat .05747 on NOMAD and one matched it. Cactus illustrates why high AUC alone can be misleading. [18 scores, split membership and export hashes](benchmarks/campaign/reports/mle-progress-c74.json) · [Official threshold logic](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/grade_helpers.py)

**Seventh task.** In [Denoising Dirty Documents](benchmarks/campaign/DOCUMENTS.md), every test page had a version of its clean original in training. All seven comparison systems scored lower median RMSE (0.00663–0.01717) than our 0.02497. In an additional five-fold test keeping whole templates together, RigorML reduced pooled RMSE from 0.05366 to 0.02660. That comparison uses the training collection and carries no benchmark rank.

### Seven systems on the same six task IDs

Each cell is the median task score from three runs. Passes count all 18 task runs at or above the corresponding bronze threshold. An invalid submission counts as a miss and suppresses that median. RigorML used task-specific development, prior research and varying CPU budgets. The published agents ran their own workflows with different models, hardware and time allowances. This is descriptive context for each task. It cannot isolate the effect of the harness.

| System | Insults ↑ | NOMAD ↓ | Pizza ↑ | Spooky ↓ | Leaf ↓ | Cactus ↑ | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RigorML pilots** | .89858 | .05747 | .69676 | .40848 | .06297 | .99884 | **9/18** |
| Famou-Agent 2.0 | .95789 | .05679 | .70079 | .24801 | .00186 | 1.00000 | 18/18 |
| AIBuildAI | .93539 | .06255 | .79324 | .22503 | .00375 | 1.00000 | 18/18 |
| MARS+ | .95484 | .04993 | .70917 | .25858 | .00000 | 1.00000 | 18/18 |
| MLEvolve | .95405 | .05979 | .69719 | .22212 | .00449 | 1.00000 | 18/18 |
| Thesis | .94839 | .06019 | — | .25761 | .00895 | 1.00000 | 17/18 |
| MLE-STAR-Pro-1.5 | .94967 | .06088 | .67572 | .28116 | .01193 | 1.00000 | 16/18 |
| R&D-Agent | .91753 | .06074 | .78955 | .26729 | .00444 | 1.00000 | 16/18 |

**What to investigate next.** NOMAD is competitive with several reference systems. On Leaf and Spooky every reference median is better. Calibration helped Spooky without closing the gap. Prioritize a new representation with separate calibration and a fresh evaluation population. For Cactus, check image equivalences and class errors on training folds before expanding the model. Insults beats the historical board maximum while trailing all seven agent medians. That contrast shows why both comparisons matter.

### Published agent results for context

The [OpenAI MLE-bench v1 main table](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/README.md#leaderboard) reports **Any Medal across 75 tasks**, mean ± standard error. Selected configurations are shown below. The table at this revision says new leaderboard submissions are paused. Additional test-feedback runs belong to a separate protocol.

| Published system | Model | Hours per task | All 75, % |
| --- | --- | ---: | ---: |
| Famou-Agent 2.0 | Gemini 3 Pro Preview | 24 | 64.44 ± 1.18 |
| AIBuildAI | Claude Opus 4.6 | 24 | 63.11 ± 0.44 |
| AIDE | Claude 3.5 Sonnet | 24 | 7.56 ± 1.60 |
| MARS+ | Gemini 3 Pro Preview | 24 | 62.67 ± 0.77 |
| MLEvolve | Gemini 3 Pro Preview | 12 | 61.33 ± 1.33 |
| Thesis | GPT-5-Codex | 24 | 48.44 ± 3.64 |
| MLE-STAR-Pro-1.5 | Gemini 2.5 Pro | 24 | 44.00 ± 1.33 |
| R&D-Agent | GPT-5 | 12 | 35.11 ± 0.44 |

The two Claude rows come from different systems and model generations. They are published results. This release ran no Claude session. The [run archive](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/runs) contains the underlying reports. The experiment mapping CSV at this revision contains unresolved Git LFS pointer conflict markers. The [reproduction code](benchmarks/release/compare.py) pins each group explicitly and checks that its aggregate matches the published percentage. The three MLEvolve reports contain 73, 74 and 74 tasks. Each includes the six shared tasks. The full-suite check counts absent tasks as misses. The [comparison file](benchmarks/release/comparisons.json) records every report path and SHA256.

## Forecasting from a sealed history

The [M3 archive study](benchmarks/system/auto/blind_series/README.md) compares one frozen forecast with 22 complete archive columns across 3,003 series. Its mean sMAPE was 12.9684 versus 12.7620 for Theta. We then tested a change on four other panels, averaging tourism frequencies together. It reduced equal-family error by 0.3625 points, with a quarterly regression and an unchanged CIF forecast. These are historical simulations. Only the original forecast preceded archive review.

## Trading research

[Ten quote rules on the same historical clock](benchmarks/system/auto/move_gate/README.md) all lost after modeled fees. The system selected no action on earlier files. A separate symmetry test changed 32,404 predictions and zero actions.

[New passive and cross-venue diagnostics](benchmarks/system/LOOPS.md#execution) separate price touches from displayed depth and stress-test a delayed external feed. They use historical observations. Live execution and profitability remain unverified.

[Four offline trading studies](benchmarks/system/TRADING.md) assess a blinded model request, an accounting counterexample, six portfolio rules and a follow-up timing hypothesis. The GPT-6.3 Astra request was explicit. The client did not independently verify the backend snapshot. Direct Brier was 0.251397, counterargument review 0.248211 and a fixed momentum forecast 0.240463 on the same 108 outcomes. Review won nine of 18 dates. The tests concern investing hypotheses and contain no live fills or broader agent ranking.

```bash
python -m rigorml trading verify
```

## Reproduce

From the checkout with the [core environment](README.md#run-a-real-experiment) installed, use the bundled records offline.

```bash
python -m benchmarks.release.iteration report.html
python -m rigorml benchmarks
python -m benchmarks.campaign.mle_progress
python -m rigorml evidence --verify
```

To verify the reference data, use a throwaway checkout with Git LFS pointers retained. The final command downloads the seven score tables and 21 grading reports into a separate cache. It checks hashes, metric directions, task coverage, ties, group totals and the published comparison record. Omit `--download` to repeat from cache.

```bash
work=$(mktemp -d)
rev=3f3a50b15ed3a7362562dd3153bae373dde8f4d5
git init -q "$work/mle"
git -C "$work/mle" fetch --depth=1 https://github.com/openai/mle-bench.git "$rev"
GIT_LFS_SKIP_SMUDGE=1 git -C "$work/mle" checkout -q FETCH_HEAD
python -m rigorml benchmarks --upstream "$work/mle" --cache "$work/cache" --download
```

This verifies stored measurements. To retrain models use the [individual MLE-bench instructions](benchmarks/campaign/MLE-BENCH.md), [numerical replay](benchmarks/system/README.md#reproduce-the-benchmark-and-promotion-decision) or [temporal replay](benchmarks/system/TEMPORAL.md). To grade reviews again use the [paired Codex protocol](benchmarks/kaggle/README.md). Live model sessions require your own account and consume its quota.
