"""Find source-located program fragments for a mechanism using the local notebook catalogue."""
from functools import lru_cache

from .campaign.expanded import Expanded
from .campaign.notebooks import paths, POLICY
from .semantic_terms import concepts, words


@lru_cache(maxsize=1)
def catalog():
    return Expanded()


def connect(text, hits, *, exclude=(), limit=3):
    """Match concepts to call types, then insist on a real directed dependency at that call site."""
    # The static corpus does not link every derivative to a paper or a competition.
    # Restrict embargoed research to the lineage-filtered evidence catalogue.
    if exclude or not hits or limit < 1:
        return []
    corpus = catalog()
    direct = set(concepts(words(text)))
    hints = [set(concepts(words(" ".join([h["title"], h["mechanism"], h["experiment"]])))) for h in hits]
    rank = []
    for label in corpus.atoms:
        name = label.split(":")[-1]
        tokens = set(concepts(words(name)))
        if not tokens:
            continue
        overlap = max((len(tokens & h) / (i + 1)**.5 for i, h in enumerate(hints)), default=0.)
        direct_count = len(tokens & direct)
        exact = any(h["id"] == label or h["method"] == name for h in hits)
        if exact or (direct_count and overlap) or (tokens and tokens <= direct):
            strength = 2*int(exact) + (direct_count+overlap)/len(tokens)**.5
            rank.append((-strength, label))
    seen, answer = set(), []
    for _, method in sorted(rank)[:10]:
        for match in corpus.search(method=method, edges_only=True, limit=8):
            if match["id"] in seen:
                continue
            row = corpus.get(match["id"])
            example = next(paths(row, 2, method), None)
            if not example:
                continue
            edge, nodes = example
            sites = [row["steps"][n] for n in nodes]
            answer.append(dict(id=match["id"], contests=match["contests"], source=row["url"],
                               digest=row["code_sha256"], method=method, edge=list(edge), sites=sites,
                               interpretation=POLICY))
            seen.add(match["id"])
            break
        if len(answer) >= limit:
            break
    return answer
