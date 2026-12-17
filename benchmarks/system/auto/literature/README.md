# Which reading route misses fewer relevant documents?

[Use the research workflow](../../../../skills/ml-research/references/exploration.md) · [Retrieval](replay.py) · [Sampling experiment](transfer.py)

The [BEIR collections](https://github.com/beir-cellar/beir) provide labeled queries and documents. Each route gets ten documents per query. A hit means at least one positively judged document was retrieved. Recall averages the fraction retrieved within each query. Report nDCG at ten with binary judgments. Unjudged items count as zero. These tests measure retrieval under incomplete judgments. They cannot establish truth, the value of reading an article or improvement on an ML task.

## Results

[Machine-readable results](results.json) include hits, misses, questions gained and lost relative to words, timing, nDCG, sampling errors and selection counts. The five panels contain 4,442 queries and 178,995 documents counting each collection separately. The table shows mean recall at ten in percent. Compare methods within a row.

| Collection | Queries | Words | Structure | Feedback | Dense | Combined | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 300 | 77.85 | 76.60 | 80.52 | 76.78 | 81.83 | 84.17 |
| FiQA | 648 | 24.41 | 24.86 | 24.47 | 46.75 | 31.90 | 43.38 |
| GIS | 885 | 34.23 | 37.44 | 33.74 | 50.38 | 40.84 | 49.49 |
| English | 1570 | 37.81 | 41.59 | 37.55 | 53.99 | 44.36 | 53.40 |
| Physics | 1039 | 37.69 | 40.57 | 37.75 | 54.35 | 44.44 | 52.39 |

On SciFact dense search found at least one relevant document on 23 questions that words missed and lost 27 questions in the other direction. On FiQA dense search rescued 207 and lost 23. Consider both directions before replacing a route. The single GPU encoding pass cost about 21 seconds for SciFact and 155 seconds for FiQA. Reuse an eligible snapshot when the corpus and permissions are unchanged. Timings are individual observations on one machine. Structural and feedback times are incremental over words.

### What sampling changed

Each cell gives squared gap error / held regret. Lower is better on both. The final column is exploratory.

| Collection | Independent | Paired | Stratified | Both | Mirror |
| --- | ---: | ---: | ---: | ---: | ---: |
| GIS | 0.012035 / 0.02641 | 0.002277 / 0.00962 | 0.011555 / 0.02760 | 0.002208 / 0.00861 | 0.002236 / 0.00895 |
| English | 0.014218 / 0.04499 | 0.002462 / 0.01500 | 0.011888 / 0.04028 | 0.002558 / 0.01654 | 0.002390 / 0.01576 |
| Physics | 0.012316 / 0.03117 | 0.002070 / 0.00996 | 0.011675 / 0.03034 | 0.002170 / 0.00935 | 0.002189 / 0.00976 |

Pairing alone reduced squared gap error by 81.1%, 82.7% and 83.2% relative to independent draws on GIS, English and physics. The average held regret fell by 63.6%, 66.7% and 68.0%. The smaller gain expected from adding strata failed on English and physics by the primary criterion. Mirror pairing reduced squared error on English while raising held regret. Lower estimation error need not change the winner in a helpful direction.

**Practical choice.** Start by judging all methods on shared examples when allowed and check the covariance of their scores. Keep an independent evaluation set. Validate the benefit of stratification locally. The results are descriptive for these collections and one split per topic. They do not measure end-to-end agent performance.

### A field alignment failure

In the three CQA slices, each collection had a single top-level query tag set. Using tags nested under the query ID gave 801, 1,066 and 952 different sets in GIS, English and physics respectively. The [extra metadata check](traits.py) reads only the current question’s tags. It compares count of matching tags, stable corpus order on ties and fusion with lexical ranks. Run `python "$study/traits.py" "$name.zip"` on the CQA archives.

Top-level tags alone gave zero hits on all three slices. Adding ID-specific tags to words moved recall from 34.23% to 37.99% on GIS, 37.81% to 37.26% on English and 37.69% to 42.79% on physics. These are exploratory comparisons with additional information. Check whether tags exist at decision time and whether they reflect later editing. Never feed an entire multi-query metadata object to the solver.

## Method

The first two collections, SciFact and FiQA, appeared in earlier work here. We chose the English, GIS and physics sections of CQADupStack before seeing their scores. These topics were separate from the first two. No guarantee of absence from encoder training. Query sets within an archive can be related.

| Route | Fixed method |
| --- | --- |
| words | Sublinear unigram TF-IDF cosine on combined title and body |
| structure | 0.5 unigram, 0.3 ordered pairs, 0.2 title. This captures document structure only |
| feedback | 0.7 original vector plus 0.3 mean of the top three lexical documents |
| dense | [BGE-M3](https://huggingface.co/BAAI/bge-m3), normalized first token, 320 token limit |
| hybrid | [Reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) of words and dense, depth 50, offset 20 |
| combined | Same fusion with all four base routes, three of which share lexical signals |

No judgments train the retrievers. The implementations preserve input order for ties within a route and first occurrence for fusion. The separate exploration queue also interleaves rival questions and transfer leads. Its full ordering and quality of human review are outside these numbers.

## Replay

Supply the original licensed ZIPs locally. Use `scifact.zip` and `fiqa.zip` from BEIR. For each CQADupStack topic copy the original `cqadupstack/TOPIC/{corpus.jsonl,queries.jsonl,qrels/test.tsv}` into `TOPIC.zip` under `TOPIC/` without the outer folder. The archive digest binds vectors to local bytes. Repacking changes the digest. The repository includes no source documents, weights or embeddings.

Run from the root with NumPy, SciPy, scikit-learn and a local PyTorch and Transformers environment for encoding. Use a fresh path for each vector file. Omit the transfer step for SciFact and FiQA. Reusing the vectors saves encoding time.

```bash
study=benchmarks/system/auto/literature
name=gis
python "$study/replay.py" "$name.zip" "$name.npz" --encode "$BGE_M3" --device cuda
python "$study/replay.py" "$name.zip" "$name.npz"
python "$study/transfer.py" "$name.zip" "$name.npz"
```

## What counts as a useful analogy?

We used the distinction between purpose and mechanism from [analogy mining](https://www.ijcai.org/proceedings/2018/736). We wanted to reduce the uncertainty of differences between search routes at a fixed inspection cost. [Common random numbers](https://business.columbia.edu/sites/default/files-efs/pubfiles/4261/glasserman_yao_guidelines.pdf) suggested judging the same queries across methods. Positive covariance reduces the variance of a difference. [Survey sampling](https://online.stat.psu.edu/stat506/Lesson06) suggested four strata by top-ten overlap between lexical and neural lists. This needs both rankings in advance and helps only if overlap separates different score gaps.

Per topic, the first two thirds by SHA-256 of query ID support 1,000 repeated simulations with seed 7716. Each method gets 24 query judgments per repeat. In stratified draws we take six per quartile and weight by population shares. The primary metric is mean squared error across the 15 pairwise nDCG differences relative to all development queries. Then compare the route selected by highest estimated nDCG with the best fixed route on the remaining third. Ties follow the order words, structure, feedback, dense, combined, hybrid. Report the resulting held gap as regret. This simulates reusing existing judgments, without measuring annotation time. Repetitions share data.

A later Crossref search surfaced a [Monte Carlo variance reduction paper](https://doi.org/10.1016/S0378-4754%2899%2900094-4) through the words *Monte Carlo*. The title was a lead. The [antithetic variates principle](https://www.cambridge.org/core/journals/mathematical-proceedings-of-the-cambridge-philosophical-society/article/abs/new-monte-carlo-technique-antithetic-variates/69A9BBEDC6A4F1B1AF7E0764CD422E15) suggested a fifth, exploratory arm after seeing GIS. Pair opposite overlap ranks and sample twelve pairs. For odd populations replace a random slot with the center with probability 24/N to keep equal inclusion. If the overlap ranking fails to induce negative dependence, the pairing may hurt.
