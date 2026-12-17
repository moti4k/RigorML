"""Development queries and simulated paths. No inference about deployed models."""

import json
import math
from random import Random

from ml_system.auto import scout, watch
from ml_system.campaign.solutions import search

CASES = [
    ("стакан и цена через секунду", ["optiver-"]),
    ("спрос магазина на завтра", ["m5-", "store-sales"]),
    ("риски невозврата кредита", ["home-credit"]),
    ("где на снимке очаг", ["siim-"]),
    ("личные нападки в комментариях", ["jigsaw-"]),
    ("распознать голос птицы", ["birdclef-"]),
]


def simulate(prob, count=2000, steps=120):
    rng = Random(74)
    hits, last = 0, 0
    for _ in range(count):
        logs = [0.] * len(watch.FRACTIONS)
        peak = 0
        for _ in range(steps):
            z = watch.update(logs, 1 if rng.random() < prob else -1, 0)
            peak = max(peak, z)
        hits += peak >= math.log(20)
        last += z >= math.log(20)
    return dict(p=prob, runs=count, horizon=steps, any_crossing=hits, last_crossing=last)


if __name__ == "__main__":
    checks = []
    for query, prefixes in CASES:
        case = dict(query=query, target=prefixes)
        for label, rows in [("prior", search(query, limit=5)),
                            ("literal", scout.find(query, expand=False)["leads"]),
                            ("expanded", scout.find(query)["leads"])]:
            contests = [r["contest"] for r in rows]
            rank = next((i for i, c in enumerate(contests, 1) if any(s in c for s in prefixes)), None)
            case[label] = dict(contests=contests, rank=rank)
        checks.append(case)
    print(json.dumps(dict(development=checks, simulation=[simulate(p) for p in (.5, .6, .7)]),
                     ensure_ascii=False, indent=2))
