# Choosing the next model from previous experiments

**When only one fit was available, the two-stage reader had the lowest average error. With three development trials, it chose the same models as the reader with no history on every task.** If the models are cheap, leave room to try them. If a single fit is expensive, a second reading of relevant past work may be worth testing.

[Protocol](PROTOCOL.md) · [Data and attribution](sources.json) · [Anonymous ballots](run/ballots) · [Choices before scoring](run/orders.json) · [Per-task measurements](run/scores.json) · [Split sensitivity](run/stress.json)

## What was held back

Eight UCI datasets provided development histories for eight candidate pipelines. Eight other UCI datasets supplied the evaluation tasks. Each reader saw only aggregate characteristics of development rows for the new task. A separate set of rows stayed outside all model choices. Identical feature vectors stayed together. We fixed the recommendations for all policies and recorded a [SHA-256 digest](run/lock) before evaluating any target model. A second run reproduced all 192 prediction hashes across historical, development and held-out predictions.

The unit is a dataset. Lower mean binary log loss is better. With three trials we took the lowest pooled three-fold development loss among the recommended methods, then refit it. Wins, ties and losses below are for a **single fit** against the mean-rank rule, with ties within 1e-10. The latter chose RBF SVC everywhere. Each evaluated method used exactly the same fits as every other policy that recommended it.

| Selection rule | One fit | W / T / L | Three trials | Reader seconds | Fit seconds, one / three |
|---|---:|:---:|---:|---:|---:|
| Fixed logistic regression | .342297 | 3 / 0 / 5 | — | 0 | .05 / — |
| Mean rank across sources | .311893 | 0 / 8 / 0 | .292101 | <.001 | .66 / 5.44 |
| Codex given profiles and menu only | .293967 | 5 / 1 / 2 | .287603 | 71.724 | .25 / 3.67 |
| TF-IDF | .310466 | 1 / 6 / 1 | .293256 | .004 | .58 / 5.72 |
| BM25 | .311893 | 0 / 8 / 0 | .302019 | <.001 | .66 / 4.87 |
| BGE-M3 | .301086 | 3 / 2 / 3 | .288381 | 4.411 | .45 / 5.42 |
| Reciprocal rank fusion | .311893 | 0 / 8 / 0 | .291373 | 4.415 | .66 / 5.46 |
| BGE cross-encoder on five fused hits | .299672 | 3 / 4 / 1 | .291373 | 7.724 | .41 / 5.32 |
| Two-hop trait graph | .309486 | 2 / 4 / 2 | .288707 | <.001 | .59 / 5.61 |
| Codex reading all source reports | .297173 | 4 / 2 / 2 | **.286402** | 28.926 | .33 / 4.37 |
| Codex selecting sources then reading | **.286931** | 6 / 2 / 0 | .287603 | 151.618 | .32 / 4.44 |
| Learned rank regression | .303605 | 4 / 2 / 2 | .293126 | .030 | .39 / 5.16 |

The two-stage reader beat the mean-rank rule by .024961 on average with a descriptive 95% paired bootstrap interval of [.013125, .037059]. Its gain over the data-only reader was .007036 [0, .018309]. They agreed on six tasks. The differences came from HTRU2 and German Credit. On German Credit the two-stage reader chose random forest (.46386) and the data-only reader chose shrinkage LDA (.50895). With three attempts both chose random forest. Across the eight tasks, direct reading improved upon the three-trial data-only reader on just one task and tied on seven. One small panel with many comparisons cannot support a general ranking.

## Does changing the split change the conclusion?

After inspecting the results we [registered a diagnostic](SENSITIVITY.md) that changes only the inner split. The two-stage and data-only readers again selected identical models across all eight tasks in each repeat. Up to three selections changed within a reader. The leading policy varied by split. Each column below still uses the **same eight audit sets**.

| Three trials | Original 3902 | Repeat 3912 | Repeat 3922 |
|---|---:|---:|---:|
| Data only or two-stage | .287603 | .290361 | .296460 |
| Direct reading | .286402 | .289161 | .296460 |
| Trait graph | .288707 | .288707 | .287308 |
| BGE-M3 | .288381 | .288381 | .288381 |
| Mean rank | .292101 | .292101 | .292101 |

## Scope and cost

These are binary classification experiments on sampled public datasets. A family here is a dataset, not an entire application domain. Public pretraining exposure is possible. We did not test open-ended engineering, leaderboard performance, causal interventions or financial returns. No method is promoted automatically.

- The statistical readers used ten binned data characteristics. The learned reader used numeric values. The graph connects datasets through shared traits and downweights common traits. The three nearest sources vote by average method rank. The source bank and [numeric profiles](run/profiles.json) were identical across readers. Source outcome access varied as specified in the protocol.
- The agents used GPT-6.3 Astra High in separate sessions with tools disabled by instruction and checked event output. The data-only and direct ballots each covered eight questions. The two-stage ballot selected three sources per question and used eight separate follow-ups. Batching, total calls and context differ. This is a comparison of complete strategies, not an isolated estimate of the value of extra context. These constrained ballots do not measure a standalone coding agent.
- All times cover **eight tasks**. The aggregate input/output tokens were 12,108/2,101 for data only, 13,521/702 for direct and 108,034/3,352 for two-stage. One timed pass gives no reliable latency ordering. Running all strategies together took eleven Codex calls, 133,663 input tokens and 6,155 output tokens. No new paid service was used.
- Building the source profiles and history cost .14 s and 10.44 s respectively. Target profiling and loading took .85 s. All target cross-validation and refits together took 12.80 s on one Mac CPU thread. Split sensitivity added 12.45 s. Fit times by policy are attributed from shared fits and should not be added together. Stored times exclude process startup and independent replay.
- The [BGE-M3 encoder](https://huggingface.co/BAAI/bge-m3) and [BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) used the same RTX 4080 SUPER in one offline job. Neural times include weight checks and loading. The joint remote job took 8.51 s including transport, with a peak of 1,169,740,800 bytes of allocated GPU tensors. The hybrid and cross-encoder figures include prerequisite ranking work. See the [device receipt](run/gpu.json).

## Verify and reuse

From a checkout with the system requirements, replay the stored choices, model selection and outcome arithmetic locally. No network, GPU, Codex call or dataset download is needed.

```bash
python -m benchmarks.system.auto.lookup.review
python -m unittest benchmarks.system.tests.test_trial_reader
```

The check compares code and decision digests and verifies the stored inputs to the readers. The digest is an integrity aid. It does not independently certify when a decision was made. For a full numerical replay, use Python 3.12, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.7.2 and one CPU thread. From the checkout root, copy only the public records to a temporary directory, then obtain the [UCI](https://archive.ics.uci.edu/) files. The [manifest](sources.json) lists creators, links, DOIs, fields, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and exact CSV hashes. No raw CSV is included.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
cp -R benchmarks/system/auto/lookup/run/. "$work/"
cd "$work"
python -m benchmarks.system.auto.lookup.fetch
python -m benchmarks.system.auto.lookup.reproduce
```

For a new study, use a separate empty directory. Review the [profiles](tasks.py), [Codex request fields](readers.py), [local weight checks](neural.py) and [decision lock](freeze.py) first. A fresh reader request uses account resources and may differ. Never forward private inputs or adapt on these held-out outcomes. To explore your own ideas without hosted calls, see [local staged reading](../../READERS.md#read-in-two-passes).
