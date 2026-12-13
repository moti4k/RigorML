"""Compare fixed retrieval policies in one GPU pass. This uses a known, authored test suite."""
import argparse
from pathlib import Path
from time import monotonic

from benchmarks.system import semantic_pilot as suite
from ml_system.semantic import _index, _terms
from ml_system.semantic_dense import batch
from ml_system.sealed import read, write
from ml_system.fit_budget import sha


def run(encoder, reranker, device):
    start = monotonic()
    cases = read(suite.CASES)
    queries = list(dict.fromkeys(c[f] for c in cases for f in suite.FORMS))
    ranked = batch(queries, encoder=encoder, reranker=reranker, device=device, limit=suite.LIMIT)
    index = dict(zip(queries, ranked, strict=True))
    vocab = {row["id"]: set(_terms(row)) for row in _index(())[0]}
    result = {}
    for method in ("bm25", "dense", "fused", "reranked"):
        def search(q, limit):
            return index[q][method][:limit]
        result[method] = suite._evaluate(search, cases, vocab)
    return dict(cases=sha(suite.CASES), encoder=encoder.name, reranker=reranker.name,
                device=device, seconds=round(monotonic()-start, 3), comparisons=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("encoder", type=Path)
    cli.add_argument("reranker", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    write(args.output, run(args.encoder, args.reranker, args.device))
