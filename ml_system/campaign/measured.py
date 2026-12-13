"""Compute comparable local effects from held predictions. Never mix them with author claims."""
from collections import defaultdict
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[2] / "benchmarks" / "system"
TESTS = {
    "regularization": ("A", "Standardized logistic regression, C=1",
                       "Increase L2 penalty tenfold, C=0.1"),
    "interactions": ("B", "Standardized logistic regression, C=1",
                     "Add pair products after preprocessing, retain C=1"),
    "oof-average": ("race", "Better pooled inner finalist",
                    "Allow equal probability averaging if pooled inner accuracy rises by at least 0.001"),
}


def normalize(text):
    return re.sub("[^a-z0-9]", "", str(text).lower())


def measured(key, exclude=()):
    if key not in TESTS:
        return None
    arm, control, intervention = TESTS[key]
    tasks = json.loads((BASE / "planning-c86-data.json").read_bytes())
    # A study-wide statement could leak a withheld task via subtraction. Withhold the whole study.
    blocked = {normalize(v) for v in exclude}
    if blocked.intersection({"openml", "cc18", "c86", "c87", "openmlcc18"}) or any(
        blocked.intersection({normalize(d["name"]), str(d["id"]), "openml" + str(d["id"])}) for d in tasks
    ):
        return None
    path = "planning-c87-results.json" if arm == "race" else "planning-c86-results.json"
    records = json.loads((BASE / path).read_bytes())
    if arm != "race":
        records = records["results"]
    keys = [(r["id"], r["seed"]) for r in records]
    if len(set(keys)) != len(keys) or set(keys) != {(d["id"], s) for s in (271, 811) for d in tasks}:
        raise ValueError("Incomplete paired comparisons")
    scores = {}
    for metric, sign in (("accuracy", 1), ("log_loss", -1)):
        paired = defaultdict(list)
        for row in records:
            a, b = ((row["planning"], row["single"]) if arm == "race" else
                    (row["scores"][arm], row["scores"]["0"]))
            paired[row["id"]].append(sign * (a[metric] - b[metric]))
        values = {d["name"]: sum(paired[d["id"]]) / 2 for d in tasks}
        gains = values.values()
        scores[metric] = dict(mean_gain=sum(gains)/len(values), wins=sum(v > 1e-12 for v in gains),
                              losses=sum(v < -1e-12 for v in gains), task_gain=values)
    caution = ("Policy comparison on reused development tasks. Unchanged single decisions are ties."
               if arm == "race" else "Two grouped splits per task. The intervals for mean accuracy include zero.")
    if arm == "B":
        caution += " The interaction fit reached the iteration cap on both theorem-proving splits."
    return dict(test=key, change=intervention, control=control, source=f"benchmarks/system/{path}",
                unit="Mean across the two seeds within each of ten tasks. Positive gain is better.",
                caution=caution, scores=scores)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=TESTS)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(measured(args.key, args.exclude), indent=2))
