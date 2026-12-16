# Is it worth reading the whole catalogue?

[Full ballots](readers/) · [Saved neural run](lab-dense.json) · [Paired downstream results](reader-transfer.json) · [Local search](SEMANTIC.md)

**Full reading recovered more annotated mechanisms. Predictions were identical on the three tested tasks.** A benchmark for finding a relevant idea and a benchmark for producing a stronger predictor answer different questions.

## What was measured

We reused the [known development questions](semantic-pilot.json) and the frozen retrieval inventory. The catalogue contains 504 records before synthesis de-duplication, 488 after. These are compact method cards. Raw programs, full articles and all other knowledge stores are outside this comparison.

Each fresh Codex session received every eligible title, mechanism, experiment, requirement and conflict, in shuffled order. It also received a shuffled batch of 60 queries in a single formulation. It had no answer key, tool access, network search or ranking hints. It could identify up to five numbered cards per query or abstain. A separate grader restored IDs and compared them with the saved annotations. Batch prompts use around 43,000 input tokens each. Requesting the same context on every individual question could be expensive.

| Reader | Direct English | English paraphrase | Russian | Correct abstentions |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 50 | 14 | 3 | 13 / 30 |
| Lightweight hybrid | 50 | 31 | 19 | 24 / 30 |
| BGE-M3 | 50 | 24 | 29 | 18 / 30 |
| Dense fusion | 50 | 27 | 31 | 10 / 30 |
| Cross-encoder with the tested cutoff | 50 | 4 | 7 | 30 / 30 |
| All cards, Codex | 50 | 50 | 50 | 30 / 30 |

Entries count exact top-five hits out of 50 positives per formulation. Full reading put the target first on 50, 47 and 46 queries, respectively. Reordering the Russian ballot gave 45 first hits, 50 top-five hits and 10 correct abstentions. This is a small internal suite with one target ID per positive and related queries in a batch. Some legitimate alternatives can miss the exact annotation. Neither fresh sessions nor random ordering eliminate possible training exposure.

[The BGE-M3 paper](https://arxiv.org/abs/2402.03216) motivates multilingual representations. This comparison uses the specific cached model and thresholds in [the retrieval implementation](../../ml_system/semantic_dense.py). It does not evaluate every embedding policy. A low-scoring hard gate can discard good ideas that no downstream model can recover.

## How many candidates survive a neural shortlist?

A separate [GPU replay](reader-recall.json) used normalized BGE-M3 embeddings of every eligible method with **no similarity floor**. These are counts of the 50 labelled positives still accessible to a hypothetical downstream reader. They are upper bounds for that reader on this benchmark.

| Candidate cap | Direct | Paraphrase | Russian |
| ---: | ---: | ---: | ---: |
| 5 | 50 | 24 | 29 |
| 25 | 50 | 32 | 38 |
| 50 | 50 | 36 | 44 |
| 100 | 50 | 41 | 47 |
| 250 | 50 | 48 | 49 |
| 488 | 50 | 50 | 50 |

Even at 250, two English paraphrases and one Russian query lost the annotated card. With this catalogue and available context, avoid mandatory neural pruning. The 488-card row is complete by construction. The ranked shortlist supplies no abstention evidence.

## Did predictions change?

Six Lab runs used the same three prior development datasets and previously reviewed standalone Codex implementations. For each task, we ran the research branch in isolation under light and full review. Each run had a budget of 16 fits, three development folds, seed 42, a separate confirmation step when needed and frozen final rows. Codex was limited to the implemented menu. We alternated which policy went first. All six audits were verified.

| Task | Held rows | Standalone | Light | Full | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| New hulls, RMSE ↓ | 70 | 1.22566 | 1.22566 | 1.22566 | Keep original |
| Future effluent, RMSE ↓ | 130 | 12.83315 | 12.03182 | 12.03182 | Same alternative |
| Request intent, accuracy ↑ | 250 | 0.988 | 0.988 | 0.988 | Keep original |

Final predictions matched element by element for every light/full pair. The reader found a group-validation or rolling-origin citation in two cases where the lighter proposal cited none. The source change did not alter the selected operator. These reused tasks cannot establish general superiority over Codex. The [November trial](FLOW.md) let both authors write new implementations instead.

## Use the two modes deliberately

```bash
python -m rigorml readall "How can I handle recurring users at an unseen site?" \
  --exclude otto-recommender-system --output cards.json
python -m rigorml lab run work/run train.csv config.json --family new-sites \
  --engine codex --read-all --analogy
```

The first command exports a local packet and mapping. Give only `instruction` and `request` to a reader. Pass `--codex` to request a hosted review instead. In Lab only branch B receives external evidence. Required exclusions are applied before constructing the inventory. Contradictory inputs are removed and unmet prerequisites are retained for review. The option is incompatible with a simultaneous embedding gate. A malformed ballot is rejected.

Start with complete review when missing a distant analogy would be costly and the eligible inventory fits the available context. For repeated small decisions choose a lighter route if a matched outcome experiment supports it. For much larger catalogues split by mechanism or task constraint, include independent cross-domain exploration and evaluate any pruning strategy before using it. Never assume a fixed top K is adequate for an untested domain.

## Reproduce

From the repository root, use a configured Codex CLI for new ballots. A fresh run may differ from the stored outputs.

```bash
python -m unittest benchmarks.system.tests.test_readall
python -m benchmarks.system.readall_pilot /tmp/new-reader.json --form ru --seed 113 --model gpt-6.3-astra
python -m benchmarks.system.reader_recall /path/to/bge-m3 /tmp/recall.json --device cuda
```

[Paired experiment runner](reader_transfer.py) · [Review code](../../ml_system/readall.py) · [Original sources](pilot-sources.json). Revision `b662dc6` preserves the Lab implementation used for the paired runs.

## Read in two passes

On [eight held-out classification datasets](auto/lookup/README.md), selecting source reports before reading them gave the lowest mean log loss for a single fit. After three development trials the two-stage and data-only readers chose identical models on every task. For cheap fits, compare a direct attempt with another experiment before spending time on a long review.

The local commands below apply a related idea to the method catalogue. The measured study used eight experiment reports, so its score does not apply directly to this interface. Export the eligible titles and constraints first. Pick any number of cards, including distant analogies. The example numbers illustrate the syntax. Use your own outline to choose the numbers.

```bash
question="What if ranking differs across sites?"
python -m rigorml readall "$question" --exclude otto-recommender-system --outline --output outline.json
python -m rigorml readall "$question" --exclude otto-recommender-system \
  --focus-from outline.json --pick 11 37 97 --output detail.json
```

By default both steps work offline. The outline records the query and a digest over the eligible cards, including sources. Keep the same query, seed and exclusions. Expansion rechecks the local catalogue and renumbers the chosen cards in pick order. Keep outlines private when a query contains confidential information. You can reopen more cards or skip the outline and use full reading. Only add `--codex` to an eligible detailed request if the question and selected evidence may be shared with the configured account.
