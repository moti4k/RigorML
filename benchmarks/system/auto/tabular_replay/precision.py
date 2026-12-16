"""Can changing only exact ties account for a discrepancy with a reference AUC?"""

import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from ml_system.auto import seal, ranking
from .audit import published_scores
from .run import read_fold, read_split, PANEL, key


def bound(p, y):
    # Only a tied positive-negative pair can move, by half a point in either direction.
    a, b = p[y], np.sort(p[~y])
    return float(
        (np.searchsorted(b, a, "right") - np.searchsorted(b, a, "left")).sum()
        / (2 * len(a) * len(b))
    )


def scan(root, checks, grades):
    ref = published_scores(root / "configs.parquet")
    out = {}
    changed = {}
    for i, side in enumerate(("val", "test")):
        excess = []
        by_family = Counter()
        by_task = Counter()
        worst = {}
        failures = 0
        count = 0
        winners = []
        for c in PANEL:
            for f, split in enumerate(read_split(root, c)):
                y, p, names, h = read_fold(root, c, f, side, split)
                record = checks["folds"][key(c, f)]
                if h != (record if i == 0 else grades["folds"][key(c, f)])["hashes"]:
                    raise ValueError("Changed forecast or label file")
                group = ref[(c["name"], f)]
                if set(group) != set(names):
                    raise ValueError("Config names differ")
                if i == 0:
                    original = next(iter(record["weights"]["single"]))
                    winners.append(
                        original == min(names, key=lambda n: (-group[n][0], n))
                    )
                    if not winners[-1]:
                        changed[key(c, f)] = dict(
                            name=c["name"],
                            ours=original,
                            published_choice=min(
                                names, key=lambda n: (-group[n][0], n)
                            ),
                        )
                scores = ranking.auc(y, p)
                if i == 1 and key(c, f) in changed:
                    row = changed[key(c, f)]
                    row.update(
                        our_held=float(scores[names.index(row["ours"])]),
                        alternative_held=float(
                            scores[names.index(row["published_choice"])]
                        ),
                    )
                diffs = np.abs(scores - np.array([group[n][i] for n in names]))
                count += len(p)
                for j in np.flatnonzero(diffs > 1e-6):
                    slack = bound(p[j], y)
                    failures += 1
                    by_task[c["name"]] += 1
                    by_family[names[j].split("_")[0]] += 1
                    if diffs[j] > slack + 1e-6:
                        excess.append(float(diffs[j] - slack))
                    if diffs[j] > worst.get("delta", 0):
                        worst = dict(
                            name=c["name"],
                            fold=f,
                            model=names[j],
                            delta=float(diffs[j]),
                            tie_bound=slack,
                        )
        out[side] = dict(
            comparisons=count,
            deviations=failures,
            by_family=dict(by_family),
            by_task=dict(by_task),
            worst=worst,
            outside_bound=len(excess),
            largest_excess=max(excess, default=0),
        )
        if winners:
            out[side]["matching_top_1"] = sum(winners)
    out["changed"] = changed
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--choices", required=True)
    cli.add_argument("--grades", required=True)
    a = cli.parse_args()
    checks = seal.load(a.root / "choices.json", a.choices)
    grades = seal.load(a.root / "grades.json", a.grades)
    if grades["choices"] != a.choices:
        raise ValueError("Wrong grading record")
    print(seal.save(a.root / "precision.json", scan(a.root, checks, grades)))
