"""Inspect concrete implementations and design a matched transfer experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

PACK = Path(__file__).with_name("methods.json")
FAMILIES = (
    {"wunder", "wunderfund", "wundernn", "connectome", "wunderfund-rnn-challenge"},
    {"jane-street", "jane-street-real-time-market-data-forecasting", "jane-street-market-prediction"},
    {"optiver", "optiver-trading-at-the-close", "optiver-realized-volatility-prediction"},
    {"polymarket", "polymarket-fees", "polymarket-2025"},
    {"imc", "imc-prosperity-2", "imc-prosperity-3", "imc-prosperity-4"},
    {"mle-bench", "ai4code"},
)


def cards():
    items = json.loads(PACK.read_bytes())
    seen = set()
    for c in items:
        p = urlsplit(c["url"])
        if (
            p.scheme != "https"
            or not p.hostname
            or p.username
            or c["id"] in seen
            or not all(
                c[k] for k in ("title", "mechanism", "control", "reject", "requires", "kind", "evidence")
            )
        ):
            raise ValueError("Invalid source card")
        seen.add(c["id"])
        if c["kind"] in {"source", "stub"}:
            if (
                not re.fullmatch("[0-9a-f]{64}", c["sha256"])
                or not re.fullmatch("[0-9a-f]{40}", c["commit"])
                or not c["url"].startswith(
                    "https://github.com/" + c["repo"] + "/blob/" + c["commit"] + "/"
                )
            ):
                raise ValueError("Repository citation needs a frozen source and file digest")
    return items


def expand(values):
    from .semantic_catalog import exclusion_keys

    keys = set(exclusion_keys(values))
    for group in FAMILIES:
        if group & keys:
            keys.update(group)
    return keys


def eligible(exclude):
    denied = expand(exclude)
    for c in cards():
        ids = [c["id"], c["url"], c.get("sha256", "")]
        if "repo" in c:
            ids.extend([c["repo"], "https://github.com/" + c["repo"]])
        if c["kind"] != "stub" and not expand(ids) & denied:
            yield c


def rank(
    query, *, exclude=(), available=(), unavailable=(), limit=5, memory=None, context=None, lexical=False
):
    """Combine word, bilingual facet and character retrieval. Keep blocked methods outside recommendations."""
    from .semantic_terms import concepts, words
    from .trading import tokens
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not query.strip() or limit < 1 or set(available) & set(unavailable):
        raise ValueError("Check task, limit and capability flags")
    history = {}
    if memory:
        from .idea_memory import ledger, summarize

        if not context:
            raise ValueError("History requires a baseline, domain, metric and direction")
        history = summarize(context, ledger(memory)[0], blocked=expand(exclude))
    rows = list(eligible(exclude))
    if not rows:
        return []

    def describe(c):
        title = " ".join([c["id"], c["title"], c["tags"]])
        return " ".join((title, title, c["domain"], c["mechanism"], c["control"]))

    def facets(s):
        return list(concepts(words(s))) + sorted(tokens(s))

    texts = list(map(describe, rows))

    def score(**kwargs):
        encoder = TfidfVectorizer(sublinear_tf=True, **kwargs)
        bank = encoder.fit_transform(texts)
        return (bank @ encoder.transform([query]).T).toarray().ravel()

    relevance = score(analyzer=words)
    if not lexical:
        relevance = (
            0.25 * relevance
            + 0.55 * score(analyzer=facets)
            + 0.20 * score(analyzer="char_wb", ngram_range=(3, 5))
        )
    ranked = []
    for c, sim in zip(rows, relevance):
        if sim < 0.025 or set(c["requires"]) & set(unavailable):
            continue
        missing = sorted(set(c["requires"]) - set(available))
        evidence = history.get(c["id"], {})
        weight = float(sim) * (1 + evidence.get("adjustment", 0)) * (0.9 if missing else 1.0)
        ranked.append(dict(**c, priority=round(weight, 6), missing=missing, history=evidence))
    return sorted(ranked, key=lambda a: (-a["priority"], a["id"]))[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--available", action="append", default=[])
    parser.add_argument("--unavailable", action="append", default=[])
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--lexical", action="store_true")
    parser.add_argument("--json", action="store_true")
    a = parser.parse_args()
    if a.audit:
        data = cards()
        print(
            json.dumps(
                {
                    "count": len(data),
                    "sources": Counter(c["kind"] for c in data),
                    "domains": Counter(c["domain"] for c in data),
                },
                indent=2,
            )
        )
        return
    if not a.task or bool(a.memory) != bool(a.context):
        parser.error("Provide a task. For optional history supply --memory and --context together")
    rows = rank(
        a.task,
        exclude=a.exclude,
        available=a.available,
        unavailable=a.unavailable,
        limit=a.limit,
        memory=a.memory,
        context=json.loads(a.context.read_bytes()) if a.context else None,
        lexical=a.lexical,
    )
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif not rows:
        print("No eligible match. Keep the independent approach.")
    else:
        for c in rows:
            print(f"\n{c['title']} · {c['id']} · priority {c['priority']}")
            if c["missing"]:
                print("Check availability of " + ", ".join(c["missing"]))
            print(
                c["mechanism"],
                "Control · " + c["control"],
                "Reject if " + c["reject"],
                c["evidence"],
                c["url"],
                sep="\n",
            )


if __name__ == "__main__":
    main()
