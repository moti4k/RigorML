"""Add reviewed mechanisms to interactive briefs without altering frozen search studies."""
from hashlib import sha256

from . import ideas

ADDITIONS = ideas.CATALOG.with_name("brief-cards-c83.json")


def catalog():
    base, first = ideas.load_catalog(ideas.CATALOG)
    extra, second = ideas.load_catalog(ADDITIONS)
    if {r["id"] for r in base}.intersection(r["id"] for r in extra):
        raise ValueError("Duplicate brief idea")
    return base + extra, sha256((first+second).encode()).hexdigest()


def search(cards, text, available, unavailable, source, limit, exclude):
    """Discard matches that rely solely on ambiguous words in a more specific phrase."""
    query = ideas.terms(text)
    ambiguous = ideas.PAPER_STOP_WORDS | set("at by into than that this your out в во на для по как из и или с от".split())
    if query.intersection({"denoising", "grayscale", "сканы", "сканов", "сканах"}):
        ambiguous.update({"document", "documents", "документов"})
    if {"log", "loss"} <= query:
        ambiguous.update({"log", "loss"})
    result = ideas.search(cards, text, available, unavailable, source=source, exclude=exclude, limit=len(cards))
    def relevant(row):
        terms = set(row["matched_terms"])
        return bool(terms - ambiguous) or {"log", "loss"} <= terms

    for group, rows in result.items():
        result[group] = [row for row in rows if relevant(row)][:limit]
    return result
