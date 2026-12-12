# Probability models and paired comparisons

[Field guide](../../GUIDE.md) · [Results](#what-changed) · [Transfer](#six-further-tests) · [Reproduction](#replay-the-studies)

Use this path when each row has a single class and the objective rewards probability quality. It supports one text field or an explicit set of finite numeric features. A temporal task needs a chronological validation protocol. The classifier here shuffles development units.

## Train and predict

Use Python 3.12 with the [core dependencies](../../ml_system/requirements.txt). Save this contract as `classes.json` and replace the example names with columns available at prediction time.

```json
{
  "id": "row_id",
  "target": "label",
  "text": "body",
  "seeds": [41, 42, 43],
  "max_fits": 8
}
```

For numeric input replace `"text": "body"` with `"numeric": ["x1", "x2"]`. Add `"group": "source_id"` when the same source contributes multiple examples. Roles must have different names. Numeric duplicates and text identical after case folding and whitespace normalization stay together. If copies span different declared groups, reconcile those groups before fitting. Check near duplicates separately.

```bash
python -m superml classify fit .superml-runs/classes --csv train.csv --contract classes.json
python -m superml classify predict .superml-runs/classes --csv new.csv --mean --output mean.csv
python -m superml guard --run .superml-runs/classes --csv new.csv --output bounded.csv
```

- Each class needs at least five training rows and representation in the fit, calibration and selection sets of every split. Repeated groups can require more examples. New rows must have unique IDs outside training and omit the target. Outputs contain the ID and one column per class, with labels sorted as strings. Match that schema to the downstream consumer.
- Use `--seed 41` instead of `--mean` to inspect one selection. Compare `selection.json` across seeds. The mean combines predicted probabilities. It does not average the metric.
- Run the same fit command to reuse a completed fit. The registration pins inputs, code and package versions. The model files use joblib. Only load a trusted local run. These generic commands run with the caller's permissions. The research drivers below isolate fit and replay in separate processes.

### Where the predictions come from

```mermaid
flowchart LR
    A[Training units] --> F[Fit on three folds]
    A --> C[Set temperature on one fold]
    A --> S[Select on one fold]
    F --> C --> S
    S --> R[Two shared deterministic full fits]
    R --> P[Apply each frozen recipe]
    P --> M[Mean class probabilities]
    M --> G[Optional per-class floor]
```

The numeric models use standardized descriptors with logistic regression and shrinkage LDA. Text models share binary word and character counts. Logistic regression uses the TF-IDF transform and multinomial NB uses the counts directly. For each learner, fit one positive inverse temperature on calibration logits. Select the raw or scaled output of either model or the equal average of both scaled models. Require an absolute selection loss gain above 0.001 to replace raw logistic. Scalar fitting follows the [temperature scaling idea](https://proceedings.mlr.press/v70/guo17a.html).

The full-data estimator receives the same inputs and parameters for every seed. Its training can be shared. Calibration and selection remain seed-specific. Changing the refit data, stochastic seed, feature transform or optimizer can invalidate reuse. Recheck calibration when a full-data refit shifts confidence.

## Compare two models from any system

Keep a separate labeled holdout. Use predictions made before opening its labels. A comparison is a final test only while the data remains outside design decisions.

```bash
python -m superml compare --truth held.csv --id row_id --target label --unit source_id \
  --metric log_loss --baseline baseline.csv --candidate mean.csv --margin 0.002
```

The truth file contains exactly the ID, target and optional unit. Replace `--unit source_id` with `--iid` for independent rows and omit the unit column. For dependent observations define a defensible source or block in advance. Resampling preassigned blocks assumes those blocks can be treated as independent. The command cannot verify when inputs became available.

- For `log_loss`, `accuracy` or `brier` supply an ID column and probabilities for every class in the same order in both files. Brier sums squared errors over classes. For `mae` or `rmse` both files need just the ID and a scalar prediction named as the target. Require identical ID order across all three files. The command rejects duplicates and incomplete pairs.
- Positive gain favors the candidate. The interval uses 2,000 paired bootstrap draws of entire units. A draw retains all rows from each sampled unit. RMSE takes one root per model after pooling. The report includes both scores, worst unit, counts of improving and worsening units, and input hashes. A lower bound above the chosen margin supports the candidate. A bound crossing the margin leaves the result uncertain. Equal aggregate scores can mask opposite unit-level effects.
- The interval is conditional on the supplied data and predictions. It does not account for searching many candidates, refitting variance or future distribution changes.

### When a single error has a cost limit

For any two aligned probability CSVs run

```bash
python -m superml guard --baseline baseline.csv --candidate mean.csv --id row_id --output bounded.csv
```

For baseline probabilities `b` and proposal `p` the output is `q_i = max(b_i / 2, z p_i)`. A single scale `z` per row restores the sum to one. Rows that already satisfy the bound stay unchanged. For any true class with positive baseline probability, `log(b_i / q_i) ≤ ln(2)`. This caps excess log loss relative to the baseline. A mistaken baseline can still have arbitrarily large loss. The floor can change the winning class and raise average loss. Use it when the application calls for that constraint.

## What changed

**C80.** The two MLE-bench populations had already informed development. The archived results remain in the [original ledger](../campaign/reports/mle-progress-c74.json). For each seed the table reports the choice frozen on development rows. Smaller log loss is better.

| Task | Matched raw logistic | 41 | 42 | 43 | Mean paired reduction [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spooky | 0.40848 | 0.35925 | 0.35488 | 0.35531 | 0.05201 [0.04325, 0.06124] |
| Leaf | 0.06297 | 0.36408 | 0.04890 | 0.05294 | −0.09234 [−0.36039, 0.05490] |

Spooky chose the calibrated blend in every split. On Leaf, the first choice classified 98 of 99 correctly but made one extremely confident error. Raw logistic got 97 right. The other two choices were blends. The joint transfer criterion failed. Neither task reached the bronze reference threshold. Confidence scaling of logistic alone lowered all six point estimates, with a positive lower bound only on Spooky. The interval averages seed differences per row before resampling rows, which can still be dependent.

Each task required six development fits, two shared full fits and six scalar calibrations. An independent schedule repeated the full fits three times per task. The two schedules produced **36 byte-identical CSV pairs**. Sharing reduced estimator attempts across both tasks from 24 to 16. Timed attempts including preprocessing and artifact writes fell from 51.81 to 31.33 seconds on one host. Startup, scalar optimization, grading and replay are excluded. [C80 receipt](../campaign/reports/mle-probability-c80.json)

## Six further tests

**C81.** A fixed protocol evaluated six additional panels with 6,661 held rows. The primary comparison was the guarded prediction against raw logistic. We also kept the unguarded mean and a fixed 50/50 blend of that mean with the baseline. Each score is log loss on one held split. The last column is a paired loss reduction for the primary comparison.

| Task | Rows | Baseline | Mean | Fixed half | Guarded | Gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 360 | 0.17049 | 0.12150 | 0.12515 | 0.12155 | 0.04894 [0.00454, 0.10541] |
| Wine | 36 | 0.08637 | 0.03410 | 0.05336 | 0.03445 | 0.05192 [0.00030, 0.14390] |
| Dry Bean | 2,722 | 0.20652 | 0.20652 | 0.20652 | 0.20652 | Tie |
| TREC | 489 | 0.40623 | 0.30093 | 0.34450 | 0.33026 | 0.07597 [0.05965, 0.09164] |
| 20 Newsgroups · recreation | 1,534 | 0.61317 | 0.32965 | 0.44676 | 0.41717 | 0.19600 [0.18358, 0.20737] |
| 20 Newsgroups · science | 1,520 | 0.64582 | 0.42672 | 0.51692 | 0.47907 | 0.16674 [0.15537, 0.17840] |

**Decision.** Try the mean first for average log loss. The guarded model passed its registered comparison with logistic. Against the unguarded mean, it cost average loss in five panels and tied on beans. On recreation the largest per-row increase relative to logistic fell from 3.386 to 0.693. These are different objectives.

Three numeric sources used a stratified holdout with repeated features grouped. Text used the source splits after removing blank text and normalized train matches, including 11 TREC repeats. The news panels share a corpus. Intervals resample equal-input groups. The small Wine holdout, reused development knowledge, single split and multiple comparisons limit broader claims. Dry Bean's identical choices produced a numerical difference of 6.27 × 10⁻²⁰ when averaged. The corrected tally treats that as a tie. [Protocol](probability-transfer-c81.json) · [Results](probability-transfer-results-c81.json) · [Registration and scope](../../experiments/journal.md)

## Replay the studies

Use a fresh directory on macOS with the core dependencies installed. The generic prediction and comparison commands above do not require the sandbox. The study drivers require it. Keep raw data and models outside the source checkout. C81 uses [scikit-learn toy data](https://scikit-learn.org/1.7/datasets/toy_dataset.html), [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), [TREC](https://cogcomp.seas.upenn.edu/Data/QA/QC/) and [20 Newsgroups](https://scikit-learn.org/1.7/datasets/real_world.html#the-20-newsgroups-text-dataset).

```bash
r=$(mktemp -d)
mkdir "$r/raw"
curl -fsSL https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip -o "$r/raw/beans.zip"
curl -fsSL https://ndownloader.figshare.com/files/5975967 -o "$r/raw/20news-bydate.tar.gz"
for f in train_5500.label TREC_10.label
do
  curl -fsSL "https://cogcomp.seas.upenn.edu/Data/QA/QC/$f" -o "$r/raw/$f"
done
python -m benchmarks.system.probability_transfer freeze "$r"
python -m benchmarks.system.probability_transfer_grade "$r"
```

For C80, follow the [MLE-bench setup](../campaign/DOCUMENTS.md#replay) through the upstream checkout. Use `root` and `rev` from that setup. Fetch only the registered archives. The benchmark preparer verifies the expected checksums.

```bash
r=$(mktemp -d)
mkdir "$r/boards"
curl -fsSL https://codeload.github.com/WenjinTao/Leaf-Classification--Kaggle/tar.gz/f2f328231acd169ffe79193775fb89de78cbc984 -o "$r/leaf.source"
curl -fsSL https://raw.githubusercontent.com/DavidAGelman/SpookyAuthorID/248b362093b2b7adc930133620a8e2fa29795473/train.csv -o "$r/spooky.source"
python -m benchmarks.campaign.mle_leaf_trial benchmarks/campaign/tasks/mle-leaf-c39.json prepare "$root/upstream" "$r/leaf.source" "$r/leaf"
python -m benchmarks.campaign.mle_spooky_trial benchmarks/campaign/tasks/mle-spooky-research-c38.json prepare "$root/upstream" "$r/spooky.source" "$r/spooky"
for task in leaf-classification spooky-author-identification
do
  curl -fsSL "https://media.githubusercontent.com/media/openai/mle-bench/$rev/mlebench/competitions/$task/leaderboard.csv" -o "$r/boards/$task.csv"
done
python -m benchmarks.campaign.probability_trial freeze "$r"
python -m benchmarks.campaign.probability_grade "$r" "$root/upstream" "$r/boards"
```
