# When does retaining every candidate help?

[Guide](../../GUIDE.md) · [Registered experiments](../../experiments/journal.md) · [Scores, ballots and hashes](stack-results.json) · [Replay](stack_report.py)

**Keep the control available.** On the Zernike digit task, accuracy rose from 0.81038 to 0.84032 when the greedy combiner could use all six predictors. Of 32 votes, 17 went to the linear model, 14 to its product variant and one to histogram boosting. On the same task the simpler original resampling policy already achieved 0.82435. This test has three different reference points.

## Using the two research modes

Decide on a mode before inspecting held labels. Follow the [CSV contract and isolation instructions](DECISION.md#run-on-your-data). The two commands below concern different hypotheses. Running both and picking the better held result requires a fresh confirmation set.

```bash
python -m superml solve .superml-runs/three --contract case.json --csv train.csv --strategy stack
python -m superml solve .superml-runs/six --contract case.json --csv train.csv --strategy feature-stack
python -m superml diagnose .superml-runs/six
```

- `stack` combines three models (12 fits for three folds) using the existing CSV menus, including text and multi-output regression. Its `original` comparison uses the [resampled rule](DECISION.md#c96--average-over-uncertain-decisions) on the same models.
- `feature-stack` combines all six candidates from [the numeric feature study](FEATURES.md), at 24 fits for three folds. It requires the standard three tabular recipes, one target and at least two varying numeric inputs. The `replacement` comparator selects three members using per-slot OOF performance. The `raw_stack` comparator uses the three original models. The `raw_stack_vs_original` contrast tests the two three-model rules separately.
- `result.json` includes the ordered library, each zero-based vote, selected counts, active members, the development metric and all held results. A count of zero means that the fitted model can be skipped during inference. A count of 32 means one learner accounts for the entire prediction. Use `solve RUN --predict future.csv --out forecasts.csv` on a trusted local run with the matching code version.

## Method

The [ensemble selection paper](https://mlanthology.org/icml/2004/caruana2004icml-ensemble/) motivates forward selection with replacement. [Super Learner](https://pubmed.ncbi.nlm.nih.gov/17910531/) motivates evaluating candidate combinations on predictions made outside the corresponding training fold. Here the combiner sees the full pooled out-of-fold matrix. Its development score reuses those same labels. The held test is separate.

Start from zero votes. Add one model at a time for 32 steps, minimizing the loss of the mixture after the new vote. Break ties by library order. Preserve repeated votes. For classifiers the objective is log loss on arithmetic probability means, including when the final metric measures accuracy, ranking or F1. For F1, choose a strict probability cutoff among 0.50, 0.35, 0.65 and 0.20 after mixing. For regression, use RMSE in the declared error space and average errors over targets. Log-scale tasks combine transformed values. The uncalibrated classifier can lose even when it ranks examples well. The policy omits the original log-loss menu's temperature grid.

## Results

All scores refer to local held data. W/T/L uses 1e-10 tolerance within each task metric. Intervals describe (wins − losses) / tasks under 10,000 paired source resamples (seeds 100 and 101). They do not measure repeated agent randomness.

| Comparison | W/T/L | 95% source interval |
| --- | --- | --- |
| C100 · stack vs historical Codex choices | 7/6/19 | [−0.656, −0.063] |
| C100 · stack vs resampling | 9/3/20 | [−0.647, 0.000] |
| C100 · stack vs pooled grid | 7/6/19 | [−0.656, −0.067] |
| C101 · six vs replacement at equal cost | 6/2/8 | [−0.563, 0.313] |
| C101 · six vs three with the same greedy rule | 9/4/3 | [0.000, 0.750] |
| C101 · three vs original resampling | 5/3/8 | [−0.625, 0.250] |

**C100** is retrospective, with 540 fits and 60.97 summed fit seconds over 45 splits of 32 tasks. We reproduced the exact held forecast hashes for all 90 historical [C95](decision-c95-votes.json) and [C96](decision-c96-votes.json) ballots. Average the two scores within each panel, then average the panels of one task. Keep the three sentiment domains together during source resampling. The two halves scored 3/3/10 and 4/3/9 against plain Codex. Codex previously picked from anonymous metric tables in two orders. The numerical combiner could weight the underlying predictions directly. This measures a constrained prediction-choice exercise. It gives no ranking of complete coding agents. See the [earlier controls](DECISION.md) for the model, prompts, information and costs.

The five text tasks went 0/0/5. Every text panel assigned all 32 votes to the joint word and character model. For YouTube, log loss was 0.18062 versus 0.13892 for the Codex choice. Both the mixture and probability scaling can change the score. For Pulsar, F1 fell from 0.85263 to 0.77647. Improving cross-entropy alone may move scores across a decision threshold in an undesirable direction.

**C101** uses [16 additional public PMLB tables](stack-c101.json) with 384 fits and 78.45 summed fit seconds. The [C99 duplicate-grouping protocol](FEATURES.md#what-transferred) uses a new sample seed of 101, up to 2,500 rows per source and split seed 577. These are distinct tables for this test with some related data families. No new Codex queries. The four positive paired intervals for the richer vs smaller stack were on Nikuradse, Zernike, Banana and Contraceptive Method. This comparison doubles the pipeline fits. Against the equal-cost comparator, only Pol had a positive interval. Per-task intervals use 1,000 resamples of the held independent units, conditional on training, without multiple-testing correction. Both strategies remain optional.

## Recheck

The archived model locks use [revision 8ef9977](https://github.com/moti4k/superml/tree/8ef9977). Use that revision for the stored predictors. A fresh run on a later revision has a different source fingerprint.

```bash
python -m benchmarks.system.stack_report
```

The offline check verifies the vote counts, exact historical comparator hashes, original scores and source units, then rebuilds the summary. To train on macOS with [pinned packages](../../ml_system/requirements.txt) use a fresh directory. Pass repeated `--hide` options to mask any extra copies of the tables. The freeze stage fits and replays all 61 exports before the separate grading step.

```bash
python -m benchmarks.system.stack_study freeze /tmp/superml-stack
python -m benchmarks.system.stack_study grade /tmp/superml-stack
```

Keep the source datasets and trained models local. The published record includes scores, decisions, timings and hashes. The study drivers protect registered paths and block the network for model workers. Only execute trusted code.
