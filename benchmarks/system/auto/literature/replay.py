"""Replay retrieval on local BEIR archives. No corpus content is emitted."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np


def read(path):
    name = path.stem
    with ZipFile(path) as z:

        def rows(file):
            with z.open(f"{name}/{file}.jsonl") as stream:
                yield from map(json.loads, stream)

        gold = defaultdict(set)
        with z.open(f"{name}/qrels/test.tsv") as f:
            for r in csv.DictReader(
                io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t"
            ):
                if int(r["score"]) > 0:
                    gold[r["query-id"]].add(r["corpus-id"])
        docs = list(rows("corpus"))
        qs = [q for q in rows("queries") if q["_id"] in gold]
    ids = [r["_id"] for r in docs]
    assert len(set(ids)) == len(ids) and set.union(*gold.values()) <= set(ids)
    assert len(qs) == len(gold) == len(set(r["_id"] for r in qs))
    return ids, [r["title"] for r in docs], [r["text"] for r in docs], qs, gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--encode", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    ids, titles, texts, qs, gold = read(args.archive)
    digest = sha256(args.archive.read_bytes()).hexdigest()
    questions = [q["text"] for q in qs]
    started = time.perf_counter()
    if args.encode:
        from ml_system.local_encoder import load

        encode = load(args.encode, args.device)
        docs = encode([(a + " " + b).strip() for a, b in zip(titles, texts)])
        queries = encode(questions)
        with args.vectors.open("xb") as f:
            np.savez(
                f,
                archive=digest,
                docs=docs,
                queries=queries,
                seconds=time.perf_counter() - started,
                model=args.encode.name,
            )
        print(
            digest, docs.shape, queries.shape, time.perf_counter() - started, flush=True
        )
        return
    from ml_system.literature import retrieve

    with np.load(args.vectors, allow_pickle=False) as v:
        if v["archive"].item() != digest:
            raise ValueError("Wrong archive")
        paths, times = retrieve(
            titles, texts, questions, vectors=(v["docs"], v["queries"])
        )
        times["encode"] = float(v["seconds"])
        model = v["model"].item()
    metrics = {}
    hits = {}
    for name, ranks in paths.items():
        hit = set()
        recall = []
        ndcg = []
        discount = 1 / np.log2(2 + np.arange(10))
        for q, order in zip(qs, ranks, strict=True):
            target = gold[q["_id"]]
            match = [ids[i] in target for i in order[:10]]
            if any(match):
                hit.add(q["_id"])
            recall.append(sum(match) / len(target))
            ndcg.append(
                float(discount[: len(match)] @ match) / discount[: len(target)].sum()
            )
        hits[name] = hit
        metrics[name] = dict(
            hits=len(hit),
            misses=len(qs) - len(hit),
            recall10=float(np.mean(recall)),
            ndcg10=float(np.mean(ndcg)),
        )
    for k, hit in hits.items():
        metrics[k].update(
            rescued=len(hit - hits["words"]), lost=len(hits["words"] - hit)
        )
    print(
        json.dumps(
            dict(
                archive=digest,
                model=model,
                documents=len(ids),
                queries=len(qs),
                metrics=metrics,
                seconds=times,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
