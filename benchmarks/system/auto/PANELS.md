# Which benchmark answers my question?

Start with the task and the cost of a wrong choice. These studies measure different decisions. An official split is evidence about the rows used. A local score on it cannot place an agent on a leaderboard.

| Question | Actual evaluation | Access and limits |
|---|---|---|
| Can I refit a small ensemble from scratch? | [AMLB](amlb_local/README.md) scored 230 runs on 13 multiclass tasks. Removing each classifier required 130 more matched runs. | Public OpenML tasks, ten original folds, custom one-core limit. Only the stack entered the harness scorer. |
| Can I screen a large candidate pool? | [TabRepo](tabular_replay/README.md) replayed 96,213 model-fold pairs on 21 binary tasks. | Download only the needed folds. Frozen archive predictions exclude training costs. |
| Are the folds really the same? | [OpenML task IDs](tabular_replay/panel.json) and actual row IDs matched for all 63 binary folds. [AMLB suite 271](https://www.openml.org/api/v1/json/study/271) also supplied the 13 multiclass tasks. | Count each dataset once. Eight binary datasets also appeared in our LCBench archive. Public metadata alone cannot license reuse in a product. |
| Should I spend more on learning curves? | [TabArena v0.1](horizon/cost/README.md) used ten classification tasks. [Equation discovery](synthesis/README.md) used another six regression tasks. | OpenML suite 457, first repeat, all three folds. Input records list provenance. Local methods only. |
| Did the pipeline clear competition thresholds? | [MLE-bench v1](../../campaign/MLE-BENCH.md) has local pilots on seven of 75 tasks. A [separate Leaf replay](../LAB-EXAMS.md) used the pinned grader. | Use only competition files you may access. Do not copy held answers into a training environment. The other 68 tasks have no pilot score. |
| Did independent planning anticipate the published methods? | [Ten archived Kaggle briefs](retrospective/README.md) with [task-specific outcomes](../../campaign/SCORECARD.md). | The retrospective uses Meta Kaggle and public links. A file listing does not grant training rights. Some final teams have no identifiable public method. |
| Does longer history change model choice? | [Forecasting](timecheck/README.md) checked two later periods on five series, with a separate prefix for the fifth. | Pinned ETT and UCI sources and licenses in the study. A later historical period is a development check. |
| Will my method generalize to other images or authors? | [Image templates](../../campaign/DOCUMENTS.md) and [text classification](../../campaign/PIZZA.md) used archived competitions. | These overlap MLE pilots. Check template and author overlap before claiming transfer. No raw image or text data distributed. |
| Can we score a financial competition against archived forecasts? | [M6](m6/README.md) covers 12 periods, 100 names and 2,423 exact team-period reference checks. A follow-up tested [four contract exits](expiry/README.md). | The authors supply a replication archive. Use the original files locally. No blanket redistribution license found. Use venue records only under applicable terms. |
| Do local improvements in a financial contest survive later data? | [Wunder Connectome](../CONNECTOME.md) compared causal students on additional validation components. The [execution study](venues/README.md) separately tested historical order timing. | Competition files require authorized access. The historical test used public sample archives. These are different outcomes. Neither measures realized profit. |
| Does an agent recover hidden structure? | [A generated drift problem](forward/README.md) was one of three tasks given to fresh sessions. | Generated locally. Once the mechanism is published, treat later attempts as replay. No general capability estimate. |
| What did the Wunder finalists actually do? | [Final standing reconciliation](retrospective/README.md#wunder--final-standings-versus-available-methods) distinguishes rank evidence from two secondary accounts. | Standings are public records. A shared alias cannot establish authorship or fill in missing code. |

## Check the tabular numbers

Run from the checkout with NumPy, SciPy, scikit-learn and threadpoolctl. No account, external files or network required.

```bash
python -m benchmarks.system.auto.check_panels
```

This checks fold completeness, receipt links, score direction, paired task summaries and contrasts. The full studies link to the raw-data procedures. To compare the older MLE reference files with a pinned upstream checkout, see the [verification commands](../../release/compare.py). The comparisons use different data, resources and submission rules. Do not add them up as a single win rate.

## Check financial forecasts separately

```bash
python -m benchmarks.system.auto.check_finance
```

This checks saved scores, paired contrasts, trade-ID counts and replication decisions. For source-level checks follow the M6 and contract-exit instructions. Seven MLE-bench pilots, ten retrospective plans and a hidden-mechanism pilot answer different questions. Their overlap and varying access paths preclude a combined agent ranking.
