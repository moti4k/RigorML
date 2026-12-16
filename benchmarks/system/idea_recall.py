"""Can a title recover methods mentioned by Kaggle solutions covering at least three ranks?"""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
from ml_system.idea_queue import document, priority, schedule, score_queries
from ml_system.idea_sources import records
from ml_system.campaign.solutions import catalog


def tasks(*, historical=True):
    # The published comparison was frozen before the December corpus refresh.
    rows, rules, _ = catalog(historical=historical)
    places, targets, titles = defaultdict(set), defaultdict(set), {}
    for r in rows:
        if r["kind"] == "primary":
            k = r["contest"]
            titles[k] = r["title"]
            places[k].add(r["rank"])
            targets[k].update(m for m, (_, _, caution) in r["methods"].items() if not caution)
    return ({k: (titles[k], sorted(targets[k])) for k in sorted(places)
             if len(places[k]) >= 3 and targets[k]}, set(rules))


def stats(rows):
    ids = sorted(rows)
    columns = ["plain", "reputation"]
    hits = np.array([[len(set(rows[k][p][:10]) & set(rows[k]["targets"]))/len(rows[k]["targets"])
                      for p in columns] for k in ids])
    diff = hits[:, 1]-hits[:, 0]
    ix = np.random.default_rng(116).integers(0, len(rows), size=(5000, len(rows)))
    return dict(contests=len(rows), wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)),
                macro_recall_at_10=dict(zip(columns, hits.mean(axis=0).round(7).tolist())),
                delta_pp=round(100*float(diff.mean()), 5),
                ci95_pp=np.quantile(100*diff[ix].mean(axis=1), [.025, .975]).round(5).tolist())


def evaluate(*, historical=True):
    panels, vocabulary = tasks(historical=historical)
    results = {}
    for fold in range(5):
        test = [k for k in panels if int(sha256(k.encode()).hexdigest(), 16) % 5 == fold]
        # Score only labels covered by the discussion annotation rules. Hold complete source lineages out.
        pool = [r for r in records(test, historical_competitions=historical) if r["method"] in vocabulary]
        if any(r["family"] in test for r in pool):
            raise ValueError("Held contest in index")
        x = score_queries([panels[k][0] for k in test], [document(r) for r in pool])
        for k, relevance in zip(test, x @ np.array([.30, .45, .25])):
            info = dict(targets=panels[k][1], fold=fold)
            for key, enabled in (("plain", False), ("reputation", True)):
                ranked = [(round(sum(priority(min(1., float(v)), r, 0., enabled).values()), 8), r)
                          for r, v in zip(pool, relevance) if v > 0.]
                ranked.sort(key=lambda t: (-t[0], t[1]["id"]))
                info[key] = [r["method"] for r in schedule([r for _, r in ranked], 10, "rank")]
            results[k] = info
    return dict(summary=stats(results), queries=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
