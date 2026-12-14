"""Recompute the sealed two-candidate comparison. One vote per dataset."""
import json
import numpy as np
from challenge_trial import NAMES, STUDY, get, seal
from ml_system.idea_challenge import decide


def report():
    sealed, inner, scores = get("sealed"), get("inner"), get("grade")
    if set(scores) != set(NAMES) or set(inner) != set(NAMES) or seal() != sealed:
        raise ValueError("Unexpected grade, decisions or inputs")
    results = {}
    changed = {"raw": [], "guided": []}
    for task in NAMES:
        menu = sealed["choices"][task]
        values = scores[task]
        if set(values) != set(menu.values()):
            raise ValueError("Unregistered candidates")
        s = {k: values[v]["balanced_accuracy"] for k, v in menu.items()}
        if not all(0 <= v <= 1 for v in s.values()):
            raise ValueError("Unexpected accuracy")
        for arm in changed:
            row = inner[task][arm]
            switch = decide(row["control"], row["candidate"], row["fold_gains"], STUDY["margin"])
            if switch != row["replace"] or row["split_sha256"] != inner[task]["raw"]["split_sha256"]:
                raise ValueError("Invalid replacement")
            if switch:
                changed[arm].append(task)
            s["solo+"+arm] = s[arm if switch else "solo"]
        results[task] = s
    ix = np.random.default_rng(116).integers(0, len(NAMES), size=(20000, len(NAMES)))
    scores = {k: np.array([s[k] for s in results.values()]) for k in results[NAMES[0]]}
    pairs = {}
    for a, b in [("solo+guided", "solo+raw"), ("solo+guided", "solo"), ("solo+raw", "solo"),
                 ("guided", "raw"), ("guided", "solo"), ("raw", "solo")]:
        d = 100*(scores[a]-scores[b])
        pairs[a+" vs "+b] = dict(mean_pp=round(float(d.mean()), 4),
                                  ci95_pp=np.quantile(d[ix].mean(axis=1), [.025, .975]).round(4).tolist(),
                                  wins=int(sum(d > 0)), ties=int(sum(d == 0)), losses=int(sum(d < 0)))
    return dict(mean_percent={k: round(float(100*v.mean()), 4) for k, v in scores.items()},
                pairs=pairs, changed=changed, tasks=results)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
