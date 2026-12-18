# Preparing a blind numerical benchmark

[Русский](EXAMS.ru.md) · [Research guide](RESEARCH.md) · [Executable tests](benchmarks/system/tests/test_exam.py)

A coordinator prepares the files. A separate solver sees only `packet/`. A judge receives frozen predictions after the final submission from every participant. The example uses artificial data and makes no network requests.

From an installed checkout run `python -m unittest benchmarks.system.tests.test_exam`. To create a small case in a fresh directory, run the following Python code.

```python
from hashlib import sha256
from pathlib import Path
import secrets
import pandas as pd
from ml_system.arena.exam import pack, panel, verify

frame = pd.DataFrame({"value": range(6), "outcome": [0, 1, 0, 1, 0, 1]})
digest = sha256(frame.to_csv(index=False).encode()).hexdigest()
spec = dict(
    family="artificial", source="generated in memory", license="example",
    source_sha256=digest, payload_sha256=[digest], difficulty="smoke test",
    brief="Estimate the probability of each numeric class.",
    constraint="One CPU, no network", unit="site", metric="log_loss", margin=0.005,
)
root = Path("private-example")
pin = pack(root, frame=frame, target="outcome", held=[False]*4 + [True]*2,
           units=["a", "a", "b", "b", "c", "c"], split="group",
           spec=spec, secret=secrets.token_bytes(32))
print(pin, panel([(root, pin)]))
print(verify(root, pin)["queries"])
```

Store both receipts outside the exercise and use a private random key per case. For real data compute the archive hash and a digest for every raw data member before transforming it. Record the transformation code, source rights, aliases, data availability, thresholds, costs and replacement rules. Check all cases together with `panel` before distributing any. The check uses declared family names and byte digests. Audit renamed, reformatted and near-duplicate data separately. The coordinator remains responsible for target proxies, overlapping windows, chronology, class definitions and rights.

For time splits pass aligned integer `decision_time` and `label_time` arrays on the same clock. Every training label must be available strictly before the first held decision. Comparison units must be disjoint across the split. Choose a unit that reflects the estimand, such as a future day for a fixed-origin forecast. Inspect ties in timestamps and delays. Include only features known at the allowed prediction time.

Mount only `packet/` read-only in a clean process with no network or access to the project, credentials, other participants or parent directory. Use a separate output directory. File permissions alone do not isolate processes sharing an account. Set compute limits in the runner. This module packages and verifies files. It does not enforce isolation, limits or a reveal schedule.

The solver reads `task.json` and `train.csv` with the encoded `answer`. Return a UTF-8 CSV using the exact `output` header and one row per query `token` in any order. Never use tokens as predictors. For log loss, `p0` corresponds to encoded class 0, and so on. Probabilities must be finite, in [0, 1] and sum to one within 1e-8. For regression provide a finite `prediction`. Lock each file and its hash before releasing results.

Verify without scoring with `python -m ml_system.arena.exam private-example --expect PIN`. Only in the judge process, call `grade(root, pin, predictions_path)` from the same module. It computes the mean loss within each unit and then across units. RMSE takes the square root after aggregation. Log loss floors the probability of the true class at 1e-15. All metrics are minimized. The caller applies the preregistered practical tie margin and reports failed deliveries separately. Preserve the evaluator revision with the receipt.

## Keeping related text together

Before fitting, call `components(texts, sources=article_ids)` from `ml_system.arena.text_groups`. Supply raw strings and aligned nonempty string IDs for indivisible documents. Omit `sources` for one document per row. Split the returned `groups` together. If A shares an article with B and B is almost identical to C, all three stay together. The labels of the components depend on row order. Keep them out of predictors.

The default check uses Jaccard similarity of character five-gram sets at 0.85 after Unicode normalization, case folding and punctuation removal. A shared rare-gram prefix reduces candidate pairs before an exact check, following the [prefix filtering principle](https://cgi.cse.unsw.edu.au/~lxue/WWW08.pdf#page=4). The implementation keeps the sets in memory. Highly repetitive data can still require quadratic work. Inspect large components, boilerplate and cross-language paraphrases separately. When strict time order is necessary, purge conflicts from training instead of moving future observations into training.

## Reranking a fixed set of candidates

[Runnable tests](benchmarks/system/tests/test_ranking_exam.py) · [Reference metric](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html)

Use `ml_system.arena.ranking_exam` for `pack`, `verify` and `grade` on ranking tasks. Set `metric="ndcg"` and a positive integer `k` in the spec. Supply `queries` with the original request IDs and `query_columns` with the names of the columns shared by the candidates in a request. Supply one row per query and candidate pair. Keep raw IDs separate. Pass both time arrays for a temporal split or omit both for a group split. Each query must stay in one unit, with one decision time, at least two distinct candidates and some positive relevance. Fix the retrieval pool before comparing models. This evaluates ordering within that pool. Evaluate candidate generation and missing relevant results separately.

The public packet uses opaque `request` keys. Return `token,score` with one finite score per row. Higher scores rank first. The judge applies linear relevance and averages gains within ties, including ties spanning the cutoff. It averages NDCG over queries within each unit before averaging units equally. Higher is better. Use `ranking_exam.panel` to verify a mixed list of numeric and ranking tasks. Preserve the private receipt, exact evaluator and environment, and run the same isolation checks as above.
