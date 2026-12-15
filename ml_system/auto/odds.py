"""Task-family weighted development frequencies. No leaderboard, audit or paper votes."""

from collections import defaultdict
import json
from math import fsum
from pathlib import Path

from .. import idea_memory as memory
from ..semantic_catalog import exclusion_keys, _key

CATALOG = Path(__file__).with_name("comparisons.json")


def corpus():
    return [
        dict(block["common"], **row)
        for block in json.loads(CATALOG.read_bytes())
        for row in block["trials"]
    ]


def index(rows):
    by_method = defaultdict(list)
    seen = {}
    for row in rows:
        signed = memory.verdict(row)
        key = memory.identity(row)
        if key in seen:
            if row != seen[key]:
                raise ValueError("Conflicting measurements for one trial")
            continue
        seen[key] = row
        by_method[(*memory.context(row), row["method"])].append(
            (row, signed, set(exclusion_keys([row["family"], row["report"]])))
        )
    return by_method


def estimate(db, query, method, exclude=()):
    """One vote at most per family. Smooth a three-way outcome with a symmetric Dirichlet prior."""
    if not isinstance(query.get("family"), str) or not _key(query["family"]):
        raise ValueError("Provide the target family for exclusion")
    blocked = set(exclusion_keys([query["family"], *exclude]))
    traits = query.get("traits", {})
    groups = defaultdict(list)
    for row, sign, keys in db.get((*memory.context(query), method), ()):
        if blocked & keys:
            continue
        w = memory.similarity(traits, row["traits"]) if traits else 1.0
        if w > 0:
            groups[_key(row["family"])].append((w, sign))
    counts = [0, 0, 0]
    totals = [[], [], []]
    for group in groups.values():
        # Average over splits within a family before summing over families.
        for sign in (-1, 0, 1):
            weights = [w for w, s in group if s == sign]
            counts[sign] += len(weights)
            totals[sign].append(fsum(weights) / len(group))
    ties, wins, losses = map(fsum, totals)
    mass = ties + wins + losses
    probs = None
    if mass >= 2.0 and len(groups) >= 3:
        # Jeffreys prior for the three categories.
        probs = {
            k: (v + 0.5) / (mass + 1.5)
            for k, v in (("win", wins), ("inconclusive", ties), ("loss", losses))
        }
    return dict(
        probability=probs,
        families=sorted(groups),
        mass=round(mass, 6),
        trials=dict(win=counts[1], inconclusive=counts[0], loss=counts[-1]),
        matched_traits=bool(traits),
    )
