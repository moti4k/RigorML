"""Derive candidate lists from authorized local snapshots. No target access."""

from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from ml_system.auto import frontier
from ml_system.fieldwork import checksum


HERE = Path(__file__).parent
TOPICS = json.loads((HERE / "topics.json").read_bytes())
PATTERNS = {
    "forest": ({"random", "forest"}, {"random", "forests"}, {"randomforest"}),
    "neighbors": (
        {"nearest", "neighbor"},
        {"nearest", "neighbors"},
        {"nearest", "neighbour"},
        {"nearest", "neighbours"},
        {"knn"},
    ),
    "radial": ({"svm"}, {"svms"}, {"support", "vector"}, {"kernel", "machines"}),
    "extra": ({"extremely", "randomized", "trees"}, {"extra", "trees"}, {"extratrees"}),
    "lda": ({"lda"}, {"linear", "discriminant"}),
    "gaussian": ({"naive", "bayes"}, {"gaussian", "bayes"}),
    "boost": ({"boosting"}, {"boosted"}, {"xgboost"}, {"lightgbm"}),
}


def candidates(entries, ranked=False):
    # At most one vote per distinct origin for each recipe. Index terms have no order.
    seen = set()
    counts = Counter()
    sources = []
    for provider, origin, words in entries:
        if origin in seen:
            continue
        seen.add(origin)
        counts[provider] += 1
        matched = [
            k for k, variants in PATTERNS.items() if any(v <= words for v in variants)
        ]
        if matched:
            sources.append(dict(provider=provider, origin=origin, methods=matched))
    votes = Counter()
    for r in sources:
        name = r["provider"]
        weight = 2 if name in ("pmlr", "crossref", "europepmc") else 1
        for method in r["methods"]:
            votes[method] += weight / counts[name] if ranked else 1
    choices = sorted(PATTERNS, key=lambda k: -votes[k])[:2]
    return dict(
        panel=["logistic", *choices],
        counts=dict(counts),
        votes=dict(votes),
        signals=sources,
    )


def propose(root):
    decisions = {k: {} for k in ("plain", "core", "expanded", "web", "ranked", "read")}
    for task, topic in TOPICS.items():
        decisions["plain"][task] = dict(panel=["logistic", "forest", "neighbors"])
        decisions["read"][task] = dict(panel=["logistic", "forest", "radial"])
        for name in ("core", "expanded"):
            start = perf_counter()
            result = frontier.explore(topic, limit=80, wide=name == "expanded")
            titles = [("pmlr", r["ref"], set(r["terms"])) for r in result["direct"]]
            decisions[name][task] = dict(
                **candidates(titles),
                index_size=result["coverage"],
                seconds=perf_counter() - start
            )
        folder = root / task
        receipt = json.loads((folder / "receipt.json").read_bytes())
        rows = [
            json.loads(line)
            for line in (folder / "catalog.jsonl").read_text().splitlines()
        ]
        if checksum(rows) != receipt["sources_digest"] or any(
            x["query"] != topic for x in receipt["requests"]
        ):
            raise ValueError("Snapshot changed")
        entries = titles + [
            (
                r["provider"],
                r["origin"].casefold(),
                set(re.findall(r"\w+", r["title"].casefold())),
            )
            for r in rows
        ]
        for name in ("web", "ranked"):
            start = perf_counter()
            decisions[name][task] = dict(
                **candidates(entries, name == "ranked"),
                snapshot=receipt["sources_digest"],
                services=[
                    {
                        k: e.get(k)
                        for k in ("provider", "status", "returned", "seconds", "http")
                    }
                    for e in receipt["requests"]
                ],
                seconds=perf_counter()
                - start
                + decisions["expanded"][task]["seconds"]
                + sum(e.get("seconds", 0) for e in receipt["requests"])
            )
    return decisions


if __name__ == "__main__":
    import sys

    print(json.dumps(propose(Path(sys.argv[1])), indent=2))
