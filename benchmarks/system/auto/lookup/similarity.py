"""Generate rankings exclusively from the development profiles."""

import json
import numpy as np
from pathlib import Path
from time import perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from ml_system.semantic_dense import BM25
from .tasks import save


def lexical(bank, queries):
    docs = [r["profile"]["text"] for r in bank.values()]
    questions = [r["profile"]["text"] for r in queries.values()]

    def order(row):
        return [int(i) for i in np.argsort(-row, kind="stable") if row[i] > 0]

    start = perf_counter()
    vector = TfidfVectorizer(ngram_range=(1, 2))
    index = vector.fit_transform(docs)
    tf = [order(v) for v in (vector.transform(questions) @ index.T).toarray()]
    lap = perf_counter()
    bm = BM25(docs)
    sparse = [order(bm.score(q)) for q in questions]
    return dict(docs=docs, queries=questions, tfidf=tf, bm25=sparse), dict(
        tfidf=lap - start, bm25=perf_counter() - lap
    )


if __name__ == "__main__":
    p = json.loads(Path("profiles.json").read_bytes())
    packet, times = lexical(p["bank"], p["queries"])
    save("inputs.json", packet)
    save("timing.json", times)
