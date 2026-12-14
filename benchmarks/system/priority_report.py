"""Recompute the equal-task paired study, without invoking any model."""
import json
import numpy as np
from priority_ballots import CONFIG, read, verify


def summarize(grade):
    choices = verify()
    if set(grade) != set(choices):
        raise ValueError("Unexpected evaluation set")
    scores = {}
    for name in CONFIG["evaluation"]:
        picks = choices[name]["picks"]
        result = grade[name]
        if (result["profile"] != choices[name]["profile"] or set(result["models"]) != set(picks.values())
                or set(picks) != set(CONFIG["policies"])):
            raise ValueError("Wrong policies or profile")
        scores[name] = {arm: result["models"][key]["score"] for arm, key in picks.items()}
    y = {arm: np.array([s[arm] for s in scores.values()]) for arm in CONFIG["policies"]}
    if not all(((v >= 0) & (v <= 1)).all() for v in y.values()):
        raise ValueError("Invalid accuracy")
    indices = np.random.default_rng(116).integers(0, len(scores), size=(20000, len(scores)))
    pairs = {}
    for a, b in [("assisted", "observations"), ("assisted", "independent"), ("priority", "observations"),
                 ("observations", "independent"), ("priority", "independent"), ("assisted", "linear")]:
        d = y[a]-y[b]
        pairs[a+"-"+b] = dict(mean_pp=round(100*float(d.mean()), 4),
                              ci95_pp=np.quantile(100*d[indices].mean(axis=1), [.025, .975]).round(4).tolist(),
                              wins=int(sum(d > 0)), ties=int(sum(d == 0)), losses=int(sum(d < 0)),
                              different_recipes=sum(r["picks"][a] != r["picks"][b] for r in choices.values()))
    return dict(mean_percent={k: round(float(100*v.mean()), 4) for k, v in y.items()}, pairs=pairs, tasks=scores)


if __name__ == "__main__":
    print(json.dumps(summarize(read("grade")), sort_keys=True, indent=2))
