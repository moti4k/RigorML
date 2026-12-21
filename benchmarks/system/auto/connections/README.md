# Which experiment could change the decision?

[Русский](README.ru.md) · [Study protocol](PROTOCOL.md) · [Measured losses](bends.json) · [Two-team comparisons](pairs.json)

Run these commands from a checkout. The map opens from disk, with no server. Choose a topic, follow a source step back to its inputs or switch to **Experiments** and change the control. Use a new filename for each export.

```sh
python -m rigorml auto graph --html map.html
python -m rigorml auto graph --stats
python -m rigorml auto graph --find "cheap trials discard late bloomers"
python -m rigorml auto graph --topic shape --metric rmse --split ordered
python -m rigorml auto scout "lead lag" --connections
```

## Work from a failure

First record an independent explanation and the units, clock and metric that would falsify it. Open the graph only in the source-review branch of a development study.

Suppose a pilot discards late improvements. The `budget` topic links two M5 solutions. One screened a subset of stores, another evaluated multiple forecast origins. On your data, hold the candidates fixed, vary stores or origins at equal cost and fully train some rejected models. Measure how much quality the pilot missed. This is a new proposal. The teams' ranks describe their submissions as a whole.

For asynchronous feeds, `lag` links two Optiver approaches. Compare peer information against own-history differences. Replay with only messages actually received at decision time. Check forecast loss separately from execution. For `fills`, [time to fill](https://arxiv.org/abs/2306.05479) and [adverse selection](https://arxiv.org/abs/2409.12721) motivate separate checks. An order can fill quickly just before an unfavorable move. These entries supply hypotheses only.

- `--find` matches phrases and combinations of symptoms in English or Russian. Add `--semantic` with the optional research dependencies to follow related method cards to topics and solution steps. Explicit matches come first. Use `--limit 1` through `--limit 10`. An empty match calls for broader research. The [example queries](queries.txt) were used during development.
- `--topic` selects one of the 23 identifiers in `--stats`. Inspect the proposed test, constraints, alternative explanation and evidence. A blank comparison means we lack a matched result. Metric and split filters apply only to the 20-task recipe comparisons.
- `--expanded` exports all nodes and typed edges as JSON. `--sources` still returns the smaller provenance view. `--exclude` accepts known source aliases, task names, source URLs and digests. Any exclusion suppresses the notebook and title layers, whose task lineage is incomplete. A proposal disappears if either solution is absent. Excluding the source paper for the bend study removes its derived comparisons. Exclusions cannot guarantee blindness. `scout --mode blind` refuses `--connections`.
- After checking the original sources, write down the strongest simple rival and a failure case. Evaluate both on fresh units. Use [the shortlist study](../shortlist/README.md) to distinguish screening mistakes from final selection mistakes.

## What is connected?

The full snapshot has **16,510 nodes and 49,920 links**. The counters below describe overlapping material.

| Layer | Contents | Interpretation |
| --- | --- | --- |
| Provenance | 749 methods, 97 local comparisons and 5 follow-ups | Inspect scope, requirements, conflicts and negative results. |
| Competitions | 146 solutions from 40 contests, 682 steps and 590 dependencies inside solutions | 75 author reports retain their attribution. [23 proposals](pairs.json) each link two different ranks in a single contest across 15 contests. |
| Code | 85,295 indexed programs, 32,806 with links across operations, 16,795 with three-call paths | 2,354 distinct typed pairs and 5,583 typed chains have examples in 3,232 programs at 14,020 call sites. |
| Reading | 31,233 PMLR title records and 19,187 [NeurIPS](https://papers.nips.cc/paper_files/paper/2024) title records from the 2015–2024 listings | 4,257 nodes are title leads only. [30 abstract reviews](briefs.json) separate reported claims from proposed checks and limitations. |
| Measurements | 540 historical recipe comparisons and 60 new contrasts including null controls | Same 20 development tables. Each row points to exact scores. |

Joining pairs by the middle operation's name permits 55,179 typed combinations. Only 5,583 have a recorded example where both edges share the same call site in one program. A repeated operation at a different location does not qualify as the middle call. The other combinations remain unconfirmed. Each program counts once per typed pattern. A declared sequence of steps, a passed value and a scored prediction carry different meanings. See the [static index](../../../campaign/NOTEBOOKS.md). No notebook was executed to build these links.

## What changed when we tried one idea?

[Work on numeric embeddings](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html) inspired a simpler test. We retained the original ridge or logistic regression features and added `max(0, x − q)` at up to four fit-only quintile thresholds. The original paper studied neural models. Each task contributes once per row. Positive percentages mean lower held loss. The median uses per-task relative changes, with RMSE or binary log loss as appropriate.

| Comparison for the continuous basis | Better | Tied | Worse | Median reduction |
| --- | ---: | ---: | ---: | ---: |
| Original linear model, primary | 17 | 1 | 2 | 3.58% |
| Step indicators | 13 | 1 | 6 | 0.90% |
| Boosting, 24 leaves | 12 | 0 | 8 | 2.50% |
| Boosting, 5 leaves with stronger regularization | 8 | 0 | 12 | −0.79% |
| Extra Trees | 10 | 0 | 10 | 0.06% |

Adding zero columns reproduced every control within tolerance. The continuous basis cut RMSE on Computers from 281.23 to 186.61 but increased it on biomass from 0.850 to 1.035. OJ had no eligible numeric columns. Comparisons against other model families are exploratory. Changes in effective regularization can also explain differences. These tasks have been inspected before. Keep a strongly regularized tree control in the next study.

## Reproduce the checks

```sh
python -m unittest benchmarks.system.tests.test_connections
python -m benchmarks.system.auto.connections.verify
python -m benchmarks.system.auto.connections.verify --html cached-abstracts
python -m benchmarks.system.auto.connections.build cached-listings --out rebuilt
python -m benchmarks.system.auto.connections.bends local-csv --download > rerun.json
```

The first verification checks all saved example paths against the bundled index. The optional second one also checks publisher HTML stored as `<id>.html` using the IDs and URLs in [briefs.json](briefs.json). The builder expects `2015.html` through `2024.html` from the annual NeurIPS listings. Compare decoded JSON because gzip headers can vary. The last command requires the ML environment and explicitly downloads the public tables if missing. Omit `--download` to use cached inputs. Compare scores and profiles, allowing for timing differences. [Input hashes](pins.json) protect the recorded study and source versions.
