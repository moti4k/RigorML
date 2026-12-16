# Local evidence retrieval

Use the knowledge-assisted branch to find a testable experiment for a development observation.
Keep the independent proposal free of this output.

```python
from ml_system.semantic import retrieve

hits = retrieve(
    "A customer reappears across visits. How should I estimate performance on new people?",
    profile={"traits": ["repeated-entities"], "specialist": "grouped"},
    exclude=["m5-forecasting-accuracy"],
    limit=5,
)
for hit in hits:
    print(hit["title"], hit["experiment"], hit["source"], hit["missing"])
```

An empty list means no candidate cleared the support checks. Each result carries a mechanism, proposed
experiment, scope, source, additional sources, dependencies, score components and outstanding assumptions.
A local trial also carries its original decision, including failures. Inspect the primary source before
adapting a suggestion. The score measures retrieval affinity. It does not estimate an effect. Keep trials
on different metrics separate and evaluate adaptations on the current deployment split.

## Expanded index

The [current replay](semantic-results.json) includes 31 matched observations, 58 paper records, 15 additional implementation reviews and 75 comparisons reported by solution authors. The source graph has 683 cards. Removing 16 duplicate guide IDs leaves 667. The [652-card replay](semantic-results-v3.json), [611-card replay](semantic-results-v2.json) and [488-card run](semantic-results-v1.json) are preserved.

The current hybrid found 50/50 direct targets, 25/50 paraphrased targets and 21/50 Russian targets in five slots. The [664-card version](semantic-results-v4.json) had 50, 27 and 19. The new inventory lost two paraphrase hits and gained two Russian hits overall. The 652-card version had 50, 27 and 18. The 611-card version had 50, 27 and 20. The research workflow uses `complementary` to keep all three shortlists after exclusions. The union can contain up to three times the requested limit. The historical numbers below apply to the original inventory.

On [12 development prompts](auto/allocation/queries.json) for the new sources, adding Russian keywords changed top-five hits from 0 to 12. These prompts informed the tags. On other wordings of the same topics the count rose from 4 to 6. This is a local vocabulary check with narrow target IDs. Other useful answers can count as misses. Run `python -m benchmarks.system.auto.allocation.retrieval` to see the failures. No downstream performance claim follows.

## Search

The local collection contains 81 [experiment cards](../campaign/idea-cards.json), 393
[method guides](../campaign/method-guides.tsv) anchored in ranked graphs, five [reviewed transfers](LAB-TRANSFERS.md) and 25 measured comparisons from
[C75](../campaign/reports/context-c75.json), [C79](../campaign/reports/context-c79.json) and
[C83](../campaign/reports/context-c83.json). For 16 method IDs with both a guide and a synthesis the
synthesis takes precedence, leaving 488 rows before result deduplication. Repeated methods and normalized
mechanisms occupy at most one result slot.

- The literal comparator uses sublinear TF-IDF cosine over titles, mechanisms, method names, keywords,
  experiments and capabilities. The hybrid also expands English and Russian stems into shared ML concepts
  and projects these features into 80 co-occurrence dimensions with a fixed-seed truncated SVD.
  It can retrieve a source with no shared literal word. All features and weights are local.
- Literal, expanded, latent and ordered-step similarities contribute 32%, 43%, 20% and 5%.
  The last feature checks for a predecessor followed by the focal operation in the query.
  A multiword request needs two clues supported together somewhere in the allowed corpus.
  Each clue can be a translated concept. Unseen vocabulary discounts the cosine scores.
  Scores below 0.085 are withheld. These are engineering choices, with no calibrated error guarantee.
- The optional profile adds a second query using task, metric, specialist, traits and up to 12
  development observation summaries. Time and group declarations supply structural traits.
  `available` and `unavailable` accept explicit capability names. Known contradictions remove a hit.
  Missing requirements remain visible in `missing`. No profile text goes to a network service.
- Pass competition slugs, case aliases, Kaggle competition URLs, evidence URLs, source hashes or row IDs
  in `exclude`. Before fitting IDF or SVD, the loader drops mixed-source guides with a held-out origin,
  syntheses with excluded evidence, studies derived from removed ideas, and copies connected by source
  digests, normalized links or identical normalized mechanisms. This includes raw/blob GitHub mirrors,
  versioned arXiv links and known panel aliases. Independent citations in one synthesis do not make two
  papers equivalent. Each distinct exclusion set has its own in-process index.

Coverage is bounded by these records and explicit source relationships. Untagged aliases, unseen rewrites
and unrecorded dependencies can escape the filter. Shared result files can suppress unrelated comparisons.
For a blind evaluation, supply all known aliases and review the allowed source list independently.
The static English/Russian vocabulary and small local topic model have limited coverage of specialist
language. A generic development profile can still suggest irrelevant experiments.

## Pilot

Run from the repository root in the project environment.

```sh
python -m benchmarks.system.semantic_pilot
python -m unittest benchmarks.system.tests.test_semantic -v
```

The first command verifies the [compact report](semantic-results.json). An explicit `--write` replaces it.
The report records catalogue and [query-set](semantic-pilot.json) hashes. Ranks appear in direct English,
descriptive English and Russian order. On positive cases 0 means the target did not appear in the first
five results. On negatives 0 means abstention and −1 a false positive, with the top ID recorded for audit.

The 60 authored tasks comprise 50 distinct target ideas and 10 out-of-scope requests. Each has three
formulations, so the 180 probes are correlated. The prompts and labels were written from the catalogue
before implementing the ranker. Direct queries intentionally use its terminology. These cases measure
navigation of known material and cannot establish generalization to unseen datasets. Each positive has
one accepted ID. A plausible alternative still counts as a miss. The pilot uses no profile or held-out
datasets. Separate tests check profile use, exclusion and copies.

| Formulation | Search | First of 50 | Top five of 50 | MRR@5 | Correct refusals of 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct English | Existing ideas | 49 | 49 | .980 | 0 |
| Direct English | Literal TF-IDF | 50 | 50 | 1.000 | 10 |
| Direct English | Hybrid | 50 | 50 | 1.000 | 6 |
| Descriptive English | Existing ideas | 9 | 21 | .269 | 1 |
| Descriptive English | Literal TF-IDF | 4 | 13 | .142 | 9 |
| Descriptive English | Hybrid | 15 | 31 | .407 | 8 |
| Russian | Existing ideas | 2 | 3 | .050 | 9 |
| Russian | Literal TF-IDF | 0 | 0 | .000 | 10 |
| Russian | Hybrid | 8 | 19 | .241 | 10 |

`campaign.ideas.search(mode="lexical")` runs on its original 81 cards with its own token rules.
The matched TF-IDF comparator uses the same 488-row pool, fields, capability rules and deduplication
as the hybrid. MRR@5 averages reciprocal rank over the 50 positives, assigning zero to misses.

Of 61 positive probes with no shared non-stop word under the matched tokenizer, hybrid found 19 targets,
literal TF-IDF found zero, and existing ideas found one. Hybrid retrieved the target across all three
formulations on 14 of 50 tasks. Both comparators did so on zero. The tradeoff was six false positives
on 30 negative probes, against one for matched TF-IDF and 20 for existing ideas. Search results require
review before any experiment. The pilot does not measure downstream ML quality.

## Neural search and source inspection

The optional search adds sparse BM25 and a multilingual encoder. Try the lightweight version first.

```bash
python -m rigorml brief "Repeated measurements on previously unseen machines" --semantic --with-code
python -m rigorml brief "Проверка прогноза для новых датчиков" --semantic \
  --encoder "$ENCODER" --device cuda --json
python -m benchmarks.system.lab_dense "$ENCODER" "$RERANKER" /tmp/lab-dense.json --device cuda
```

Set `ENCODER` and `RERANKER` to existing trusted local [BGE-M3](https://huggingface.co/BAAI/bge-m3)
and [BGE reranker v2 M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) directories.
The optional path was tested with PyTorch 2.8.0+cu128 and Transformers 4.56.0. Loading is local only,
remote code is disabled and the CPU path uses float32. GPU inference uses float16. Lab hashes model
artifacts and stores the retrieved packet. Keep the optional environment pinned for repeatability.
The same `--encoder`, `--device` and optional `--reranker` flags work for Lab's research branch.

The [BGE-M3 paper](https://arxiv.org/abs/2402.03216) motivates multilingual representations.
Here BM25 is an independent lexical index. [The implementation](../../ml_system/semantic_dense.py)
computes normalized first-token vectors on up to 320 tokens per input, keeps cosine above .45,
and combines ranked lists from BM25, the encoder and the lightweight hybrid by reciprocal rank
fusion with offset 20. The pilot takes 12 per list before cutting to five. Optional cross-encoder
reranking discards logits at or below −4. These thresholds are fixed heuristics.
[BEIR](https://arxiv.org/abs/2104.08663) motivates comparing both lexical and neural methods
across formulations. Our authored queries cover one collection.

| Top five contained the target | Direct English /50 | Descriptive English /50 | Russian /50 | No literal overlap /61 | Correct abstentions /30 |
|---|---:|---:|---:|---:|---:|
| Lightweight hybrid | 50 | **31** | 19 | 19 | 24 |
| BM25 | 50 | 14 | 3 | 0 | 13 |
| BGE-M3 dense | 50 | 24 | 29 | **30** | 18 |
| Three-list fusion | 50 | 27 | **31** | **30** | 10 |
| Fusion with strict reranking | 50 | 4 | 7 | 7 | **30** |

The [GPU receipt](lab-dense.json) covers the same 180 prompts as the first pilot.
It took about 72 seconds including model loading on an RTX 4080 SUPER. Fusion improved Russian
target recall but gave irrelevant answers to 20 of the 30 negative probes. Strict reranking
discarded useful analogies. Both paths remain optional. Changing thresholds on these queries
requires a new independent evaluation.

### From a match to code

`--with-code` looks for an actual call site for each endpoint of an indexed pipeline edge.
[The bridge](../../ml_system/code_analogies.py) joins compatible methods to the existing static
notebook collection. A code graph indicates operations and dependencies found by inspection.
It cannot identify a causal score gain or establish a leaderboard rank. Follow the source, verify
the data timing and isolate the change on development data.

When an exclusion list is present the bridge returns no snippets because derivative provenance is
incomplete. For tasks prohibiting research use `lab run ... --no-retrieval` and keep prior solutions
outside the workspace. For permitted research, Lab keeps the original query and gives the specialist
and prior follow-ups one combined extra vote. Repeated source URLs get one slot. Only B receives
this evidence.
