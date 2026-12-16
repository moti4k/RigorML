"""Reconstruct choices while refusing new agent calls and changed neural inputs."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ml_system.trial_reader import recommend
from .neural import votes
from .readers import collect
from .similarity import lexical
from .tasks import MENU, TARGETS, HERE, digest, save


def read(path):
    return json.loads(path.read_bytes())


def neural_orders(packet, gpu):
    if digest(packet) != gpu["packet"]:
        raise ValueError("Mismatched neural inputs")
    d = np.array(gpu["dense"])
    z = np.array(gpu["logits"])
    n, k = len(packet["queries"]), len(packet["docs"])
    if (
        d.shape != (n, k)
        or z.shape != (n, 5)
        or not np.isfinite(d).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid scores")
    dense = np.argsort(-d, axis=1, kind="stable").tolist()
    fusion = [
        votes(rankings, k)
        for rankings in zip(packet["tfidf"], packet["bm25"], dense, strict=True)
    ]
    if gpu["fused"] != fusion:
        raise ValueError("Changed shortlist")
    cross = [
        [order[j] for j in np.argsort(-score, kind="stable")]
        for order, score in zip(fusion, z, strict=True)
    ]
    return dict(dense=dense, fusion=fusion, cross=cross)


def host_cost(root, group):
    keys = (
        ["shortlist", *(f"focus_q{i}" for i in range(len(TARGETS)))]
        if group == "hierarchy"
        else [group]
    )
    calls = [read(root / "ballots" / (k + ".json"))["receipt"] for k in keys]
    for r in calls:
        if not (
            r["events"]["turn_completed"]
            and not r["events"]["unexpected_item_types"]
            and r["requested_model"] == "gpt-6.3-astra"
            and r["effort"] == "high"
            and len(r["usage"]) == 1
        ):
            raise ValueError("Agent protocol failure")
    return dict(
        calls=len(calls),
        seconds=round(sum(r["seconds"] for r in calls), 4),
        **{
            f: sum(r["usage"][0][f] for r in calls)
            for f in ("input_tokens", "output_tokens", "cached_input_tokens")
        },
    )


def signatures():
    files = [
        HERE / f
        for f in (
            "PROTOCOL.md",
            "tasks.py",
            "prepare.py",
            "sources.json",
            "readers.py",
            "similarity.py",
            "neural.py",
            "freeze.py",
            "evaluate.py",
        )
    ]
    files.append(HERE.parents[3] / "ml_system/trial_reader.py")
    from hashlib import sha256

    return {
        f.name: sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in files
    }


def prepare_orders(root):
    p = read(root / "profiles.json")
    bank, queries = p["bank"], p["queries"]
    packet, times = lexical(bank, queries)
    if packet != read(root / "inputs.json"):
        raise ValueError("Inconsistent lexical ranks")
    gpu = read(root / "gpu.json")
    ranks = neural_orders(packet, gpu)
    elapsed = read(root / "timing.json")
    cost = {
        "tfidf": elapsed["tfidf"],
        "bm25": elapsed["bm25"],
        "dense": gpu["dense_seconds"],
    }
    cost["fusion"] = sum(cost.values())
    cost["cross"] = cost["fusion"] + gpu["rerank_seconds"]
    ranks.update(tfidf=packet["tfidf"], bm25=packet["bm25"])
    orders = {"linear": {q: ["linear"] for q in queries}}
    trace = {}
    usage = {"linear": {"seconds": 0}}
    for name in ("global", "graph", "learned", *ranks):
        start = perf_counter()
        out = recommend(
            bank,
            queries,
            list(MENU),
            policy="external" if name in ranks else name,
            orders=ranks.get(name),
        )
        usage[name] = {"seconds": cost.get(name, 0) + perf_counter() - start}
        trace[name] = {
            k: dict(sources=r["sources"], fallback=r["fallback"])
            for k, r in out.items()
        }
        orders[name] = {k: r["methods"] for k, r in out.items()}

    def unavailable(*a, **kw):
        raise ValueError("Missing sealed ballot")

    ballots = collect(p, root / "ballots", reader=unavailable)
    for name, answers in ballots.items():
        usage[name] = host_cost(root, name)
        orders[name] = {k: answers[f"q{i}"] for i, k in enumerate(queries)}
    receipts = {
        f.name: digest(read(f)) for f in sorted((root / "ballots").glob("*.json"))
    }
    return dict(
        code=signatures(),
        bank=digest(p),
        gpu=digest(gpu),
        ballots=receipts,
        orders=orders,
        trace=trace,
        usage=usage,
    )


if __name__ == "__main__":
    result = prepare_orders(Path("."))
    save("orders.json", result)
    print("Record this digest separately before evaluating", digest(result))
