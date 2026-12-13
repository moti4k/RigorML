"""Reproduce the local retrieval pilot. The ranker never imports benchmark queries."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from ml_system.campaign import ideas
from ml_system.semantic import _index, _terms, lexical, retrieve
from ml_system.semantic_terms import words


CASES = Path(__file__).with_name("semantic-pilot.json")
REPORT = CASES.with_name("semantic-results.json")
FORMS = ("direct", "paraphrase", "ru")
LIMIT = 5


def _evaluate(search, cases, vocabulary):
    # Positive labels have a rank in [1,5], with 0 for a miss. For negatives,
    # 0 denotes an abstention and -1 a false positive, recorded separately for review.
    ranks = {}
    false_positives = {}
    form_scores = {}
    positive = [c["case"] for c in cases if c["expected"]]
    negative = [c["case"] for c in cases if not c["expected"]]
    for form in FORMS:
        positions = {}
        disjoint = []
        for case in cases:
            key, label = case["case"], case["expected"]
            ids = [row["id"] for row in search(case[form], limit=LIMIT)]
            if label:
                positions[key] = ids.index(label) + 1 if label in ids else 0
                if vocabulary[label].isdisjoint(words(case[form])):
                    disjoint.append(key)
            else:
                positions[key] = -1 if ids else 0
                if ids:
                    false_positives[f"{key}/{form}"] = ids[0]
            ranks.setdefault(key, []).append(positions[key])
        form_scores[form] = {
            "hit1": sum(positions[key] == 1 for key in positive),
            "hit5": sum(positions[key] > 0 for key in positive),
            "mrr5": round(sum(1 / positions[k] for k in positive if positions[k]) / len(positive), 4),
            "no_literal_overlap": len(disjoint),
            "no_literal_hit5": sum(positions[key] > 0 for key in disjoint),
            "correct_abstentions": sum(positions[key] == 0 for key in negative),
        }
    return {
        "forms": form_scores,
        "hit5_all_forms": sum(all(ranks[k]) for k in positive),
        "correct_abstention_all_forms": sum(not any(ranks[k]) for k in negative),
        "false_positives": false_positives,
        "ranks": ranks,
    }


def evaluate():
    cases = json.loads(CASES.read_bytes())
    with threadpool_limits(limits=1):
        rows = _index(())[0]
    cards, _ = ideas.load_catalog()

    def legacy(text, limit):
        hits = ideas.search(cards, text, limit=limit, mode="lexical")["ready"]
        return [{"id": "idea:" + row["id"]} for row in hits]
    vocabulary = {row["id"]: set(_terms(row)) for row in rows}
    keys = [c["case"] for c in cases]
    labels = [c["expected"] for c in cases if c["expected"]]
    if len(set(keys)) != 60 or len(keys) != 60 or len(set(labels)) != 50 or len(labels) != 50:
        raise ValueError("Expected 50 distinct mechanisms and 10 negative cases.")
    if not set(labels) <= vocabulary.keys():
        raise ValueError("A label is absent from the allowed catalogue.")
    return {
        "version": 1,
        "cases_sha256": sha256(CASES.read_bytes()).hexdigest(),
        "catalog_sha256": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "records": len(rows),
        "record_types": dict(Counter(row["id"].partition(":")[0] for row in rows)),
        "positives": len(labels),
        "negatives": len(cases) - len(labels),
        "rank_order": list(FORMS),
        "legacy_ideas": _evaluate(legacy, cases, vocabulary),
        "lexical": _evaluate(lexical, cases, vocabulary),
        "hybrid": _evaluate(retrieve, cases, vocabulary),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the tracked compact report")
    options = parser.parse_args()
    result = evaluate()
    if options.write:
        REPORT.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    for mode in ("legacy_ideas", "lexical", "hybrid"):
        print(mode, json.dumps({k: v for k, v in result[mode].items() if k != "ranks"}, indent=2))
    if not options.write and result != json.loads(REPORT.read_bytes()):
        raise SystemExit("Results differ from the checked-in report.")


if __name__ == "__main__":
    main()
