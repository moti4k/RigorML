# Follow an observation beyond the current catalog

Start with the strongest independent attempt. A useful search question names the observed failure, a competing explanation and the comparison that could settle it. Keep blind evaluations isolated.

```bash
python -m rigorml auto frontier "nonlinear dimension reduction residual regression" --limit 3
python -m rigorml auto frontier "residual regression" --pivot v267/chen25ap --history
python -m rigorml auto frontier "нелинейные взаимодействия и ошибки регрессии" --add-volume 151
```

The first command works offline with the Python standard library. The second follows an article and includes prior experiment notes. The third fetches only a numbered publisher listing for this run. English terms have the broadest coverage. Russian anchors cover some common ML concepts. You can pass several pivots or volumes.

**Keep evidence separate.** A title is an unreviewed lead. The index contains publisher IDs and distinct normalized terms. The direct list ranks matches by inverse document frequency with a length correction. Neighboring papers contribute terms for a second search. Adjacent results have no shared query terms. A link can suggest a question. Read the actual assumptions, method, comparison and negative results before citing it as support. With `--history`, the tool shows matching [trial notes](../../../../ml_system/auto/trial_notes.json) separately, checks each linked report's digest and withholds the conclusion if it changed. File identity does not establish transfer.

In a test query, [Chen et al.](https://proceedings.mlr.press/v267/chen25ap.html) suggested a nonlinear representation and [Hong et al.](https://proceedings.mlr.press/v235/hong24b.html) a dependence-based direction. These are candidate follow-ups. The [measured experiment](../directions/README.md) instead used a residual moment motivated by Li. Its second panel tempered an encouraging first result. On a new problem with a symmetric response, test whether the quadratic moment cancels before paying for another model.

## Search a wider set of publications

Add `--wide` to include 119 more volumes. Compare `core_suggestions`, `suggested_terms` and `combined_suggestions` before following a lead. The [comparison across twelve collections](../literature_growth/README.md) explains why automatic promotion was withheld. A public lookup includes the expanded results separately. Repeated Crossref titles are flagged for version checks.

## Search live sources

Use only approved public terms. With the system dependencies, the following sends two distinct queries to Crossref and GitHub. Private task text, residuals, column names and the offline query stay local. Lookup is read-only. Responses are untrusted metadata. An unavailable provider is shown separately from an empty result. The public route in unattended runs and open research rounds also checks the local proceedings index. Direct article links never grant evidence IDs in the research ledger.

```bash
python -m rigorml auto frontier "private local topic" --limit 10 \
  --public-topic "principal hessian directions" \
  --public-topic "nonlinear sufficient dimension reduction"
```

Queries can be repeated after an experiment. The live route requests up to 20 results per provider per query. Follow a changed assumption or an unexplained error, inspect the strongest opposing observation and register the specific locator in the fieldwork ledger. A bespoke idea needs no paper ID.

## What the index adds

[Publisher](https://proceedings.mlr.press/) · [Index and volume digests](../../../../ml_system/auto/proceedings.json) · [Frozen test](PROTOCOL.md) · [Results](results.json)

17 volumes contributed 10,454 entries, including six prefaces removed before indexing. These 10,448 leads cover several editions of ICML, AISTATS, UAI and COLT as well as health, biological modeling and negative findings. They do not count as full-text reviews. New volumes outside this snapshot can be searched without changing it.

We hid one known term per eligible title. Only [ICML 2023](https://proceedings.mlr.press/v202/) and [2024](https://proceedings.mlr.press/v235/) formed the search index for this test. Each query could propose ten terms. Higher is better.

| Later collection | Eligible / skipped | Frequency | One result | Up to twelve results | Additional hits / lost hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ICML 2025](https://proceedings.mlr.press/v267/) | 3091 / 239 | 10.64% | 7.99% | 18.96% | 367 / 28 |
| [AISTATS 2025](https://proceedings.mlr.press/v258/) | 547 / 36 | 6.58% | 8.78% | 21.94% | 78 / 6 |

The multi-record approach still misses most masked terms. The test measures completion from related titles. It does not evaluate citation truth, Russian language recall, full-text understanding or downstream model improvement. Rebuild against public HTML with the first command. A changed publisher page fails the snapshot check. The second command reproduces the test offline.

```bash
python -m benchmarks.system.auto.frontier.build cache
python -m benchmarks.system.auto.frontier.study
```

## What we borrowed from other systems

| Design reference | Decision for RigorML |
| --- | --- |
| [AIDE](https://github.com/WecoAI/aideml) and [AI Scientist v2](https://github.com/SakanaAI/AI-Scientist-v2) explore branches with metric feedback | Keep the prior entry, branch on a new explanation, then compare under one evaluator. Count the two related projects as related evidence. |
| [RD-Agent](https://github.com/microsoft/RD-Agent) links research hypotheses and implementation | Write the change and a way to refute it before investing in training. |
| [autoresearch](https://github.com/karpathy/autoresearch) compares changes in a fixed training window | Keep lineages comparable. For late-learning candidates first establish a meaningful scale. |
| [STORM](https://github.com/stanford-oval/storm) explores multiple perspectives | Send distinct public questions and preserve the direct answer alongside indirect leads. |
| [Asta Paper Finder](https://github.com/allenai/asta-paper-finder) distinguishes its evaluation snapshot from its online product | Pin the evaluation index and keep added listings separate. |
| [MLE-bench](https://github.com/openai/mle-bench) grades submissions independently | Freeze predictions before judging them, retain each seed and report failures. |

These are comparisons of documented designs. See [benchmark scope](../../../../BENCHMARKS.md) for what has actually been run.
