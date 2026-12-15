"""Summarize prior primary decisions. No updating from any of the current task's labels."""

from collections import defaultdict
from pathlib import Path
from ..semantic_catalog import exclusion_keys
from .seal import load


def summarize(reports, card, skip, source):
    exclude = set(exclusion_keys([card["family"], *skip]))
    seen = set()
    by_lens = defaultdict(list)
    for path, ticket in reports:
        r = load(Path(path), ticket)
        if r.get("schema") != "rigorml.research.audit/1":
            raise ValueError("Expected a research audit")
        audit = r["audit"]
        family = set(exclusion_keys([audit["family"]]))
        if not family or family & exclude or r["data"] == source:
            raise ValueError("Prior observation overlaps the current task")
        if audit["metric"] != card["contract"]["metric"] or r["domain"] != card["domain"]:
            continue
        if seen & family or r["data"] in seen:
            raise ValueError("Use one prior per independent family")
        seen.update(family)
        seen.add(r["data"])
        winner = audit["selected"]
        if winner == audit["control"]:
            continue
        comparison = audit["comparisons"][0]
        if comparison["candidate"] != winner or comparison["control"] != audit["control"]:
            raise ValueError("Primary contrast changed")
        ci = comparison["ci95"]
        change = 1 if ci and ci[0] > 0 else -1 if ci and ci[1] < 0 else 0
        strategy = r["ideas"][winner]["strategy"]
        by_lens[strategy].append(dict(report=ticket, family=audit["family"], change=change))
    # One vote per family. An uncertain result does not move the prior.
    result = []
    for name, votes in by_lens.items():
        score = sum(r["change"] for r in votes) / (2 + sum(abs(r["change"]) for r in votes))
        result.append(dict(strategy=name, priority=score, observations=votes))
    return sorted(result, key=lambda r: (-r["priority"], r["strategy"]))
