"""Frozen ten-dataset follow-up to the exploratory UCR ablations."""

import json
from pathlib import Path
import sys
import numpy as np
from . import components, evaluate as study, fetch
from ..research_review import read


def recipes():
    parents = study.recipes()
    controls = components.variants(parents["analogy"])
    return {
        "analogy": parents["analogy"],
        "repeat_levels": controls["repeat_levels"],
        "plain": parents["plain"],
        "no_raw_kernel": controls["no_raw_kernel"],
    }


def compare(rows):
    expected = read("archive30/later")
    arms = recipes()
    if len(expected) != 10 or set(expected) & set(study.NAMES) or set(expected) != set(rows):
        raise ValueError("Unexpected transfer population")
    for name in expected:
        row = rows[name]
        if row["sha256"] != expected[name]["sha256"] or set(row["runs"]) != set(arms):
            raise ValueError("Input or policy changed")
        for record in row["runs"].values():
            if not 0 <= record["score"] <= 1 or not 0 <= record["cpu_s"] < float("inf"):
                raise ValueError("Invalid accuracy or cost")
            if "failure" in record:
                if record["score"] != 0:
                    raise ValueError("Failures score zero")
            elif len(bytes.fromhex(record["digest"])) != 32:
                raise ValueError("Missing prediction digest")
    scores = {
        k: np.array([rows[name]["runs"][k]["score"] for name in expected]) for k in arms
    }
    out = {}
    for k, score in scores.items():
        d = scores["analogy"] - score
        draws = np.random.default_rng(42).choice(d, (10000, len(d))).mean(1)
        out[k] = dict(
            mean=float(score.mean()),
            full_delta=float(d.mean()),
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            losses=int((d < 0).sum()),
            interval=np.quantile(draws, [0.025, 0.975]).tolist(),
            cpu=sum(x["runs"][k]["cpu_s"] for x in rows.values()),
            failures=sum("failure" in x["runs"][k] for x in rows.values()),
        )
    return out


def refit(folder, target):
    expected = read("archive30/later")
    inputs = {name: row["sha256"] for name, row in expected.items()}
    target.mkdir()
    fitted = study._grade(folder, target, recipes(), hashes=inputs)
    result = {name: dict(sha256=inputs[name], runs=runs) for name, runs in fitted.items()}
    (target / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--download":
        fetch.download(Path(sys.argv[2]), read("archive30/later"))
    else:
        rows = read("archive30/later") if len(sys.argv) == 1 else refit(*map(Path, sys.argv[1:]))
        print(json.dumps(compare(rows), indent=2))
