"""Locate where a policy change stops affecting the experiment. Read-only and offline."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import evolution as ev
from .challenge import verify
from .sealed import read


def trace_case(folder, measurement):
    report = read(verify(folder / "audit.json", measurement["report"]))
    verify(folder / "decision.json", report["decision"])
    if report["score"] != measurement["score"] or report["control"] != measurement["control"]:
        raise ValueError("Inconsistent grades")
    with np.load(verify(folder / "audit.npz", report["predictions"]), allow_pickle=False) as archive:
        if str(archive["selected"]) != report["selected"] or str(archive["run"]) != report["run"]:
            raise ValueError("Mismatched audit export")
        y = archive["candidate"]
        base = archive["control"]
        if y.shape != base.shape or len(y) != report["rows"]:
            raise ValueError("Unmatched predictions")
    recipes = {p.stem: read(p)["step"]["recipe"] for p in sorted(folder.glob("trial*.json"))}
    recipes["control"] = "control"
    return dict(order=list(recipes.values())[:-1],
                final=sorted(recipes[j] for j in report["selected"].split("+")),
                prediction=y, base=base, score=report["score"])


def changes(a, b):
    if (a["prediction"].shape != b["prediction"].shape or
            not np.array_equal(a["base"], b["base"])):
        raise ValueError("Different audit controls or prediction shapes")
    return dict(order=a["order"] != b["order"], menu=sorted(a["order"]) != sorted(b["order"]),
                final=a["final"] != b["final"], predictions=not np.allclose(
                    a["prediction"], b["prediction"], rtol=0, atol=1e-12),
                score=a["score"] != b["score"])


def trace(root):
    records = ev.records(root)
    if not records or records[0]["registration"] != ev.digest(read(root / "registration.json")):
        raise ValueError("Missing or changed registry")
    result = []
    for r in records[1:]:
        if "round" not in r:
            continue
        i = r["round"]
        proposal = read(root / f"proposal-{i}.json")
        if ev.digest(proposal) != r["proposal"]:
            raise ValueError("Changed proposal")
        counts = Counter()
        for j, row in enumerate(r["rows"]):
            if row["error"] or not row["eligible"]:
                counts["excluded"] += 1
                continue
            sides = [trace_case(root / f"round-{i}-{j}-{k}", m)
                     for k, m in enumerate(row["measurements"])]
            counts.update(changes(*sides))
            counts["pairs"] += 1
        result.append(dict(level=proposal["level"], action=r["action"], replay=r["replay"],
                           changes=dict(counts)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.registry), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
