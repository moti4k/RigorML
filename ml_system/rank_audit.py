"""Diagnose dependence of top-k membership on row order. No labels or returns."""

import csv
import io
import math
from collections import defaultdict


def audit(groups, k):
    """Groups contain unique (item ID, finite binary64 score) pairs in observed order."""
    if type(k) is not int or k <= 0:
        raise ValueError("Provide a positive integer k")
    total = flat = unstable = replaced = full = 0
    examples = []
    for decision, pairs in groups:
        if not isinstance(decision, str) or not decision.strip():
            raise ValueError("Missing decision key")
        rows = list(pairs)
        if len(rows) <= k:
            raise ValueError("Each decision needs more than k items")
        seen = set()
        for item, value in rows:
            if not isinstance(item, str) or not item.strip() or item in seen:
                raise ValueError("Expected distinct nonempty item keys per decision")
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError("Expected finite scores")
            seen.add(item)
        ordered = sorted(rows, key=lambda x: x[1], reverse=True)
        total += 1
        flat += int(ordered[0][1] == ordered[-1][1])
        threshold = ordered[k - 1][1]
        if threshold != ordered[k][1]:
            continue
        tied = [item for item, s in ordered if s == threshold]
        slots = k - sum(1 for _, s in ordered if s > threshold)
        # Reversing the input exchanges the first and last eligible members.
        # This realizes the largest possible change under a stable sort.
        changes = min(slots, len(tied) - slots)
        unstable += 1
        replaced += changes
        full += int(changes == k)
        if len(examples) < 5:
            examples.append(
                dict(decision=decision, tied=len(tied), slots=slots, changed=changes)
            )
    if not total:
        raise ValueError("No decisions")
    return dict(
        decisions=total,
        k=k,
        constant=flat,
        cutoff_ties=unstable,
        disjoint_on_reversal=full,
        changed_slots=replaced,
        total_slots=total * k,
        examples=examples,
        scope="Descending scores, stable sort, exact ties. No labels, execution or return evidence.",
        next_test=(
            "Replay reversed order and a prespecified tie policy against a neutral control."
            if unstable
            else "No exact cutoff ties. Check score precision, clocks and universe membership."
        ),
    )


def from_csv(raw, k):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["decision", "item", "score"]:
        raise ValueError("Expected decision,item,score header")
    groups = defaultdict(list)
    for row in reader:
        if len(row) != 3:
            raise ValueError("Expected three fields in each row")
        decision, item, score = row
        groups[decision.strip()].append((item.strip(), float(score)))
    return audit(groups.items(), k)
