"""CQA follow-up. Audit field alignment before using extra topic metadata."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ml_system.explore import strings
from ml_system.literature import fuse


def profile(row):
    meta = row["metadata"]
    nested = meta.get(row["_id"])
    if not isinstance(nested, dict) or "tags" not in nested:
        raise ValueError("Missing query-specific tags")
    return strings(meta, "tags"), strings(nested, "tags")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    path = parser.parse_args().archive
    start = time.perf_counter()
    name = path.stem
    gold = defaultdict(set)
    postings = defaultdict(list)
    ids = []
    docs = []
    queries = []
    with ZipFile(path) as z:
        with z.open(f"{name}/qrels/test.tsv") as f:
            for r in csv.DictReader(
                io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t"
            ):
                if int(r["score"]) > 0:
                    gold[r["query-id"]].add(r["corpus-id"])
        with z.open(f"{name}/corpus.jsonl") as stream:
            for i, r in enumerate(map(json.loads, stream)):
                for tag in strings(r["metadata"], "tags"):
                    postings[tag].append(i)
                ids.append(r["_id"])
                docs.append((r["title"] + " " + r["text"]).strip())
        with z.open(f"{name}/queries.jsonl") as stream:
            for r in map(json.loads, stream):
                if r["_id"] in gold:
                    queries.append((r["_id"], r["text"], *profile(r)))
    assert len(queries) == len(gold) == len(set(x[0] for x in queries))
    loaded = time.perf_counter()

    def rank(tags):
        count = Counter(i for t in tags for i in postings[t])
        return sorted(count, key=lambda i: (-count[i], i))[:50]

    old = [rank(x[2]) for x in queries]
    tags = [rank(x[3]) for x in queries]
    matched = time.perf_counter()
    vectorizer = TfidfVectorizer(
        dtype=np.float32, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    index = vectorizer.fit_transform(docs)
    scores = (vectorizer.transform([x[1] for x in queries]) @ index.T).tocsr()
    words = [
        row.indices[np.lexsort((row.indices, -row.data))[:50]].tolist()
        for row in scores
    ]
    metrics = {}
    for label, orders in [
        ("top_level", old),
        ("by_id", tags),
        ("words", words),
        ("words_and_tags", [fuse(pair) for pair in zip(words, tags)]),
    ]:
        recalls = [
            len({ids[j] for j in order[:10]} & gold[q[0]]) / len(gold[q[0]])
            for order, q in zip(orders, queries, strict=True)
        ]
        metrics[label] = dict(
            hits=sum(x > 0 for x in recalls), recall10=float(np.mean(recalls))
        )
    print(
        json.dumps(
            dict(
                queries=len(queries),
                different=sum(x[2] != x[3] for x in queries),
                distinct_top_level=len(set(frozenset(x[2]) for x in queries)),
                distinct_by_id=len(set(frozenset(x[3]) for x in queries)),
                metrics=metrics,
                read_seconds=loaded - start,
                both_tag_searches_seconds=matched - loaded,
                total_seconds=time.perf_counter() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
