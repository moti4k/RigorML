"""Rank local reading leads. No remote calls, catalog imports or judgment inputs."""

import time


def fuse(orders):
    """Reciprocal ranks over distinct IDs with stable ties."""
    scores = {}
    for order in orders:
        for i, key in enumerate(dict.fromkeys(order), 1):
            scores[key] = scores.get(key, 0) + 1 / (20 + i)
    return sorted(scores, key=scores.get, reverse=True)


def retrieve(titles, texts, questions, *, vectors=None, depth=50):
    """Use only the supplied collection. Bound dense score memory to a query batch."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not titles or not questions or len(titles) != len(texts) or depth < 1:
        raise ValueError("Supply aligned documents, queries and a positive depth")
    times = {}
    paths = {}
    started = time.perf_counter()
    documents = [(a + " " + b).strip() for a, b in zip(titles, texts)]

    def features(docs, n):
        vectorizer = TfidfVectorizer(
            ngram_range=(n, n),
            dtype=np.float32,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        try:
            index = vectorizer.fit_transform(docs)
        except ValueError as exc:
            if "empty vocabulary" in str(exc):
                return None
            raise
        return index, vectorizer.transform(questions)

    def sparse_order(row):
        return row.indices[np.lexsort((row.indices, -row.data))[:depth]].tolist()

    base = features(documents, 1)
    if base is None:
        raise ValueError("No searchable text")
    matrix, query = base
    scores = (query @ matrix.T).tocsr()
    paths["words"] = [sparse_order(row) for row in scores]
    times["words"] = time.perf_counter() - started

    started = time.perf_counter()
    pairs = features(documents, 2)
    headings = features(titles, 1)
    structural = scores * 0.5
    for extra, weight in ((pairs, 0.3), (headings, 0.2)):
        if extra is not None:
            structural = structural + weight * (extra[1] @ extra[0].T)
    paths["structure"] = [sparse_order(row) for row in structural.tocsr()]
    times["structure_extra"] = time.perf_counter() - started
    del pairs, headings, structural, scores

    started = time.perf_counter()
    from scipy.sparse import csr_matrix

    # Sparse centroid avoids a dense vocabulary-sized vector per question.
    weights, rows, cols = [], [], []
    for i, order in enumerate(paths["words"]):
        for j in order[:3]:
            rows.append(i)
            cols.append(j)
            weights.append(1 / min(len(order), 3))
    mix = csr_matrix(
        (weights, (rows, cols)),
        shape=(len(questions), len(documents)),
        dtype=np.float32,
    )
    expanded = query * 0.7 + (mix @ matrix) * 0.3
    paths["feedback"] = []
    for i in range(0, len(questions), 32):
        paths["feedback"].extend(
            sparse_order(row) for row in (expanded[i : i + 32] @ matrix.T).tocsr()
        )
    times["feedback_extra"] = time.perf_counter() - started

    if vectors is not None:
        started = time.perf_counter()
        docs, qs = vectors
        if (
            docs.ndim != 2
            or len(docs) != len(documents)
            or qs.shape != (len(questions), docs.shape[1])
        ):
            raise ValueError("Embedding rows must match documents and queries")
        if not all(np.isfinite(v).all() for v in vectors):
            raise ValueError("Nonfinite embeddings")
        dense = []
        for i in range(0, len(qs), 32):
            for row in qs[i : i + 32] @ docs.T:
                dense.append(np.argsort(-row, kind="stable")[:depth].tolist())
        paths["dense"] = dense
        times["dense_search"] = time.perf_counter() - started
    started = time.perf_counter()
    paths["combined"] = [fuse(orders)[:depth] for orders in zip(*paths.values())]
    if vectors is not None:
        paths["hybrid"] = [
            fuse(pair)[:depth] for pair in zip(paths["words"], paths["dense"])
        ]
    times["fusion_extra"] = time.perf_counter() - started
    return paths, times
