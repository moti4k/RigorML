# SuperML benchmarks

[Home](README.md) · [Agent reviews](#agent-reviews) · [Model search](#model-search) · [MLE-bench](#mle-bench) · [Reproduce](#reproduce)

**Which question are you trying to answer?** Reviews measure what an agent recommends. Model comparisons measure predictions on the same held rows. MLE-bench pilots compare task scores against frozen reference boards. Each has a different denominator.

The [original comparison](benchmarks/release/comparisons.json) and [seventh reference panel](benchmarks/release/documents-c82.json) are separate records. Use `python -m superml benchmarks` to recompute the review totals, model comparisons and task medians from the local files. The [full verification](#reproduce) also checks 28 external files.

## Does adapting to development errors improve accuracy?

[100 classification tasks](benchmarks/system/REPAIR.md) gave 62 wins, 33 ties and 5 losses against the initial linear model. Against stronger fixed alternatives the tally was 27 / 49 / 24. A specialized policy lost by 0.53 percentage points on 36 additional tasks. The agent comparisons below use a different experimental design.

[Six short-horizon market rules](benchmarks/system/CROSSING.md) were measured against delayed crossing and abstention on recorded BTCUSDT quotes. Every active rule lost at an assumed 0.5 basis points per side on the later files at 250 ms.

Download the [portable HTML report](https://github.com/moti4k/superml/releases/download/v1.2.0/SuperML-1.2-report.html) or rebuild it with `python -m benchmarks.release.field_report report.html`. It includes per-task results, adjustable cost assumptions, a second trading study with paired exits and all 22 reading notes.

## Does better retrieval improve predictions?

The [catalogue reader](benchmarks/system/READERS.md) found the annotated ID in the top five for 50 of 50 Russian prompts. The saved dense fusion run found 31. In a separate three-task comparison, the final predictions matched exactly under both full and lightweight review. The [conditional fill study](benchmarks/system/FLOW.md) reports a small gain with an uncertain final interval. The [retrospective protocol](benchmarks/system/REFLECT.md) retains the unsuccessful tests as well.

## SuperML Lab · December 2026

[Scores by task and seed](benchmarks/system/LAB-RESULTS.md) · [Data and terms](benchmarks/system/PILOT-SOURCES.md) · [Agent programs](benchmarks/system/lab-entries.json) · [Retrieval](benchmarks/system/SEMANTIC.md) · [External exams](benchmarks/system/LAB-EXAMS.md)

| Comparison | Wins | Ties | Losses | Scope |
|---|---:|---:|---:|---|
| Production vs first Codex program | 2 | 10 | 0 | Three seeds |
| Contest vs first Codex program | 5 | 4 | 3 | Three seeds |
| Production vs Codex with one revision opportunity | 1 | 11 | 0 | Seed 42 only |
| Contest vs Codex with one revision opportunity | 3 | 7 | 2 | Seed 42 only |
| Both branches vs A alone | 1 | 6 | 5 | Equal fit cap, contest |
| Experimental source transfers vs standard proposals | 2 | 7 | 3 | Same known tasks, equal fit cap, contest |

Each task contributes one signed comparison after averaging seeds. Lab could spend extra training to challenge Codex. The last two rows isolate decisions within Lab. A tie frequently means the original predictor was retained. These measurements share datasets and cannot establish a general advantage across new tasks. The separate [Leaf replay](benchmarks/system/LAB-EXAMS.md) earned no medals in three runs and adds no new task to historical coverage.

A [separate five-source study](benchmarks/system/LAB-WAVE.md) tested an allocation update on 5,509 additional rows. Two wins, a tie and two losses left the mean effect unresolved. The registry retained its previous version.

## What changed in the latest studies?

| Question | Matched comparison | Result |
|---|---|---|
| Can research improve an agent's original model? | [Nine datasets and 16 panels](benchmarks/system/CHALLENGE.md), 192 fits and a separate audit | One improvement, one regression, 14 retained originals. Extra compute for alternatives |
| Does short-term direction translate to an executable gain? | [Five level-one books](benchmarks/system/MICROSTUDY.md), one historical day | Queue sign gave +0.066 basis points on the midpoint and −3.509 crossing both sides at 100 ms. Quote diagnostic only |
| Can an agent pick a rule from the metric alone? | [32 historical tasks](benchmarks/system/METRIC-POLICY.md) with 90 recorded Codex choices | 16 wins, four ties and 12 losses. The interval spans zero |
| Does pooled calibration help? | [12 PMLB datasets](benchmarks/system/consensus-results.json), two seeds per dataset | 11 wins over the SuperML transfer control and one loss |
| Should all folds have to agree? | Same forecasts, with and without a veto | Four wins and eight losses for the veto |
| Can a finer F1 threshold fix the shortfall? | [Six prior splits](benchmarks/system/F1.md) with the same probabilities | Two tasks improved and two declined vs the original. Only one beat the archived Codex mean |
| Can an agent find a known solution? | [12 development queries](benchmarks/campaign/SOLUTIONS.md) for the organizer summaries | All 12 retrieved the expected contest first. These are lookup checks |

The agent comparison is retrospective. The PMLB experiment measured prediction quality under a fixed training budget. It had no Codex arm.

## Agent reviews

| Evaluation | Plain | With skills | Wins / ties / losses for skills |
| --- | ---: | ---: | ---: |
| Codex · three contest reviews | 21/24 | **23/24** | 2 / 1 / 0 |
| Claude Code · historical ML and agent prompts | 282/510 | **450/510** | 32 / 0 / 2 |
| Claude Code · historical non-ML controls | **31/60** | 30/60 | 2 / 0 / 2 |

**Codex.** The same model (`gpt-6.2-sol`) received the same source packet in each pair. The treatment included five SuperML skill files. One reviewer scored anonymized answers on four criteria worth two points each. Optiver improved from 7 to 8, Jane Street tied at 8 and M5 improved from 6 to 7. Both M5 answers missed a seasonal baseline. With one response per arm, the two-point difference is exploratory. A separate [identical-instructions check](benchmarks/kaggle/REFINEMENT.md) varied by three points. [Six responses, ratings and assignment](benchmarks/kaggle/runs/2026-12-08/) · [Cases and rubric](benchmarks/kaggle/cases.json)

**Claude Code.** The [original snapshot](SOURCE_SNAPSHOT.json) includes a [38-prompt evaluation](TESTED_TASKS.md). Three model judges rated each answer with a 15-point rubric using the median score. The table separates 34 ML and agent tasks from four controls. Combined totals were 313/570 plain and 480/570 with skills. GPU tasks were judged on plans and code. This is historical evidence about that snapshot. A fresh paired evaluation of this release on current Claude models remains open.

The two protocols differ in models, cases and judges. Neither gives a Codex-versus-Claude ranking or an estimate of end-to-end competition performance.

## From Codex decisions to predictions

The [ten-task comparison](benchmarks/system/INVESTIGATION.md#what-changes-when-codex-sees-more-evidence) measures a different outcome from the reviews. Codex selected two additions to a fixed classifier. We measured held accuracy after grouped model selection, with ten logical fits per decision.

| Context | Mean accuracy | Mean log loss |
| --- | ---: | ---: |
| Plain task | 82.8885% | 0.53088 |
| Earlier SuperML brief | 82.8860% | 0.53048 |
| Brief and development diagnostics | 82.8660% | 0.53125 |

The added diagnostics tied plain on nine tasks and lost on one. No default change. Each model saw two option orders and two grouped splits. Token budgets differed. [Votes](benchmarks/system/planning-c86-votes.json), [paired intervals](benchmarks/system/planning-c86-summary.json) and a [separate ten-fit model screen](benchmarks/system/planning-c87-summary.json) are published separately from the historical release totals above.

## Prediction rules under a common fit budget

Two [held CSV studies](benchmarks/system/DECISION.md) compared one numerical policy per study with the earlier SuperML rule and ordinary Codex (`gpt-6.3-astra`) choosing from a grid. Each split used 12 shared pipeline fits. Codex saw anonymous score tables, twice in shuffled order. SuperML could recompute metrics on individual development predictions. These experiments isolate the selection stage. They do not measure autonomous end-to-end agent competence.

| Study | Tasks | Against prior SuperML · W/T/L | Against Codex · W/T/L | Net wins / tasks vs Codex, 95% interval |
|---|---:|---:|---:|---:|
| [Transfer check](benchmarks/system/decision-c95-summary.json) | 16 | 9/6/1 | 3/9/4 | −0.063 [−0.357, 0.286] |
| [Resampled rule](benchmarks/system/decision-c96-summary.json) | 16 | 11/2/3 | 7/3/6 | +0.063 [−0.375, 0.500] |

The policies used different source panels. Neither passed its promotion gate. Across 45 evaluated splits, 540 pipeline fits and 90 Codex ballots, the [paired follow-up](benchmarks/system/decision-c97.json) isolated an F1 gain from the decision threshold on five of six panels with a positive lower bound. Four datasets supplied those six panels. The follow-up is descriptive and uses no new fits. Both tools are opt-in. The original `run` path remains unchanged.

[C98 and C99](benchmarks/system/FEATURES.md) isolate numeric feature engineering on 24 historical UCI and 16 distinct PMLB tasks. Ramps improved the linear control on 18 and 12 tasks respectively. In C99 the full feature policy won eight and lost eight against a two-seed ensemble with the same fit count. Recheck both tables with `python -m benchmarks.system.feature_report`.

[C100 and C101](benchmarks/system/STACKING.md) test greedy combination. The 12-fit strategy scored 7/6/19 against 32 historical Codex menu choices aggregated from 90 votes. The richer 24-fit strategy scored 6/2/8 against the same-budget feature replacement method on 16 further tasks. Run `python -m benchmarks.system.stack_report` for paired source intervals.

[C102–C104](benchmarks/system/CALIBRATION.md) test probability calibration. Among seven previously studied log-loss tasks the calibrated variant beat the historical Codex menu score six times. On seven additional official text test sets totaling 26,399 examples, calibration improved log loss on five and hurt on two with all top-class predictions unchanged. No new Codex ballots. Reproduce the scores with `python -m benchmarks.system.calibration_report` and the loss breakdown with `python -m benchmarks.system.confidence_audit`.

## Model search

Each comparison uses the same held population and metric for both arms. A win is any positive difference in the correct direction at stored precision. Win counts do not measure statistical significance. Two seeds on each dataset share a task definition.

| Comparison | Datasets × seeds | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| Neutral search vs regularized linear model | 7 × 2 | 13 | 0 | 1 |
| Neutral search vs FLAML 2.3.6 | 5 × 2 | 5 | 0 | 5 |
| Guided vs neutral search | 7 × 2 | 6 | 2 | 6 |

The panel covers Titanic, House Prices, Amazon Employee Access, Bike Sharing, SMS Spam, Spaceship Titanic and Disaster Tweets. FLAML ran on the five non-text tasks. It searched for up to 30 seconds or 40 iterations. Each SuperML policy screened at most four candidates and advanced three to cross-validation. Search costs differ. Neutral beat FLAML twice on House Prices and twice on Amazon. FLAML beat neutral twice on Bike Sharing and twice on Spaceship Titanic. Titanic split by seed. [Per-task metrics and intervals](benchmarks/system/RESULTS.md#earlier-seven-dataset-benchmark) · [Raw scores](benchmarks/system/results.json)

**Decision.** Neutral remains the default in `fit`. A targeted Spaceship feature bundle merits a local check. The [promotion test](benchmarks/system/promotion-result.json) and [option-order sensitivity study](benchmarks/system/SKILL-CHOICE.md) give insufficient evidence for globally preferring guided selection.

**Time series.** Across eight evaluation origins on ETTh1 and ETTh2, a 48-hour forecast using daily and weekly structure reduced mean scaled error from 1.0117 to 0.8741. The [daily transfer study](benchmarks/system/ORIGINS.md) and [execution study](benchmarks/system/TEMPORAL.md) include negative findings. The forecasting results establish no live trading return.

### Probability classification

In [C80 and C81](benchmarks/system/PROBABILITIES.md), sharing two deterministic full refits per task reduced the work on two reused MLE-bench populations from 24 to 16 estimator fits with all 36 forecast files unchanged. On Spooky the three selected losses were 0.35925, 0.35488 and 0.35531 against 0.40848 from raw logistic. Leaf included one loss of 0.36408 against 0.06297. The joint transfer criterion failed.

On six further panels, raw logistic lost to the guarded model five times and tied once. The same models without the guard achieved lower average loss on those five panels. The two news panels come from the same corpus. Neither study changes the six-task comparison below.

## MLE-bench

**SuperML has no official agent leaderboard position.** Seven Lite tasks have local research runs, each with seeds 41, 42 and 43. Fifteen Lite, 38 Medium and 15 High tasks remain unmeasured. Four tasks crossed a medal threshold on every run. The same held split is reused within each task and some seeds produced identical predictions.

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

**Seventh task.** In [Denoising Dirty Documents](benchmarks/campaign/DOCUMENTS.md), every test page had a version of its clean original in training. All seven comparison systems scored lower median RMSE (0.00663–0.01717) than our 0.02497. In an additional five-fold test keeping whole templates together, SuperML reduced pooled RMSE from 0.05366 to 0.02660. That comparison uses the training collection and carries no benchmark rank.

### Seven systems on the same six task IDs

Each cell is the median task score from three runs. Passes count all 18 task runs at or above the corresponding bronze threshold. An invalid submission counts as a miss and suppresses that median. SuperML used task-specific development, prior research and varying CPU budgets. The published agents ran their own workflows with different models, hardware and time allowances. This is descriptive context for each task. It cannot isolate the effect of the harness.

| System | Insults ↑ | NOMAD ↓ | Pizza ↑ | Spooky ↓ | Leaf ↓ | Cactus ↑ | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperML pilots** | .89858 | .05747 | .69676 | .40848 | .06297 | .99884 | **9/18** |
| Famou-Agent 2.0 | .95789 | .05679 | .70079 | .24801 | .00186 | 1.00000 | 18/18 |
| AIBuildAI | .93539 | .06255 | .79324 | .22503 | .00375 | 1.00000 | 18/18 |
| MARS+ | .95484 | .04993 | .70917 | .25858 | .00000 | 1.00000 | 18/18 |
| MLEvolve | .95405 | .05979 | .69719 | .22212 | .00449 | 1.00000 | 18/18 |
| Thesis | .94839 | .06019 | — | .25761 | .00895 | 1.00000 | 17/18 |
| MLE-STAR-Pro-1.5 | .94967 | .06088 | .67572 | .28116 | .01193 | 1.00000 | 16/18 |
| R&D-Agent | .91753 | .06074 | .78955 | .26729 | .00444 | 1.00000 | 16/18 |

**What to investigate next.** NOMAD is competitive with several reference systems. On Leaf and Spooky every reference median is better. Calibration helped Spooky without closing the gap. Prioritize a new representation with separate calibration and a fresh evaluation population. For Cactus, check image equivalences and class errors on training folds before expanding the model. Insults beats the historical board maximum while trailing all seven agent medians. That contrast shows why both comparisons matter.

### Official main table for context

The [OpenAI MLE-bench v1 main table](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/README.md#leaderboard) reports **Any Medal across 75 tasks**, mean ± standard error. Selected configurations are shown below. The table at this revision says new leaderboard submissions are paused. Additional test-feedback runs belong to a separate protocol.

| Published system | Model | Hours per task | All 75, % |
| --- | --- | ---: | ---: |
| Famou-Agent 2.0 | Gemini 3 Pro Preview | 24 | 64.44 ± 1.18 |
| AIBuildAI | Claude Opus 4.6 | 24 | 63.11 ± 0.44 |
| MARS+ | Gemini 3 Pro Preview | 24 | 62.67 ± 0.77 |
| MLEvolve | Gemini 3 Pro Preview | 12 | 61.33 ± 1.33 |
| Thesis | GPT-5-Codex | 24 | 48.44 ± 3.64 |
| MLE-STAR-Pro-1.5 | Gemini 2.5 Pro | 24 | 44.00 ± 1.33 |
| R&D-Agent | GPT-5 | 12 | 35.11 ± 0.44 |

The [run archive](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/runs) contains the underlying reports. The experiment mapping CSV at this revision contains unresolved Git LFS pointer conflict markers. The [reproduction code](benchmarks/release/compare.py) pins each group explicitly and checks that its aggregate matches the published percentage. The three MLEvolve reports contain 73, 74 and 74 tasks. Each includes the six shared tasks. The full-suite check counts absent tasks as misses. The [comparison file](benchmarks/release/comparisons.json) records every report path and SHA256.

## Trading research

[Four offline trading studies](benchmarks/system/TRADING.md) assess a blinded model request, an accounting counterexample, six portfolio rules and a follow-up timing hypothesis. The GPT-6.3 Astra request was explicit. The client did not independently verify the backend snapshot. Direct Brier was 0.251397, counterargument review 0.248211 and a fixed momentum forecast 0.240463 on the same 108 outcomes. Review won nine of 18 dates. The tests concern investing hypotheses and contain no live fills or broader agent ranking.

```bash
python -m superml trading verify
```

## Reproduce

From the checkout with the [core environment](README.md#run-a-real-experiment) installed, use the bundled records offline.

```bash
python -m superml benchmarks
python -m benchmarks.campaign.mle_progress
python -m superml evidence --verify
```

To verify the reference data, use a throwaway checkout with Git LFS pointers retained. The final command downloads the seven score tables and 21 grading reports into a separate cache. It checks hashes, metric directions, task coverage, ties, group totals and the published comparison record. Omit `--download` to repeat from cache.

```bash
work=$(mktemp -d)
rev=3f3a50b15ed3a7362562dd3153bae373dde8f4d5
git init -q "$work/mle"
git -C "$work/mle" fetch --depth=1 https://github.com/openai/mle-bench.git "$rev"
GIT_LFS_SKIP_SMUDGE=1 git -C "$work/mle" checkout -q FETCH_HEAD
python -m superml benchmarks --upstream "$work/mle" --cache "$work/cache" --download
```

This verifies stored measurements. To retrain models use the [individual MLE-bench instructions](benchmarks/campaign/MLE-BENCH.md), [numerical replay](benchmarks/system/README.md#reproduce-the-benchmark-and-promotion-decision) or [temporal replay](benchmarks/system/TEMPORAL.md). To grade reviews again use the [paired Codex protocol](benchmarks/kaggle/README.md). Live model sessions require your own account and consume its quota.
