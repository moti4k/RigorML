"""Exploratory component removal on a previously examined task panel."""

from pathlib import Path
import json
import sys
import numpy as np
from benchmarks.system.auto.archive30 import evaluate as study
from benchmarks.system.auto.research_review import read


def variants(base):
    def edit(before, after):
        if base.count(before) != 1:
            raise ValueError("Unexpected parent recipe")
        return base.replace(before, after)

    return {
        "no_changes": edit("(Z, np.diff(Z,axis=1))", "(Z,)"),
        "repeat_levels": edit("np.diff(Z,axis=1)", "Z[:, 1:]"),
        "no_raw_kernel": edit("for A in (F,Z):", "for A in (F,):"),
        "equal_votes": edit("np.exp(12*acc)", "1.0"),
    }


def compare(rows):
    expected = variants(study.recipes()["analogy"])
    parent = read("archive30/results")
    if set(rows) != set(study.NAMES) or any(set(row) != set(expected) for row in rows.values()):
        raise ValueError("Incomplete panel")
    result = {}
    for arm in expected:
        diffs = []
        families = {}
        for name in sorted(rows):
            control = rows[name][arm]
            full = parent[name]["analogy"]
            for record in (control, full):
                if ("failure" in record or not 0 <= record["score"] <= 1
                        or not np.isfinite(record["cpu_s"]) or record["cpu_s"] < 0
                        or len(bytes.fromhex(record["digest"])) != 32):
                    raise ValueError("Missing or invalid prediction")
            delta = full["score"] - control["score"]
            diffs.append(delta)
            families.setdefault(study.family(name), []).append(delta)
        values = [np.mean(v) for v in families.values()]
        draws = np.random.default_rng(42).choice(values, size=(10000, len(values))).mean(1)
        result[arm] = dict(
            full_accuracy=float(np.mean([row["analogy"]["score"] for row in parent.values()])),
            control_accuracy=float(np.mean([row[arm]["score"] for row in rows.values()])),
            control_cpu=round(sum(row[arm]["cpu_s"] for row in rows.values()), 3),
            full_minus_control=float(np.mean(diffs)),
            families=len(values),
            family_delta=float(np.mean(values)),
            family_interval=np.quantile(draws, [0.025, 0.975]).tolist(),
            wins=sum(d > 0 for d in diffs),
            ties=diffs.count(0),
            losses=sum(d < 0 for d in diffs),
        )
    return result


def refit(folder, target):
    programs = variants(study.recipes()["analogy"])
    target.mkdir()
    result = study._grade(folder, target, programs)
    (target / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    if len(sys.argv) == 1:
        rows = read("archive30/controls")
    else:
        rows = refit(*map(Path, sys.argv[1:]))
    print(json.dumps(compare(rows), indent=2))
