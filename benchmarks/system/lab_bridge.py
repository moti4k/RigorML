"""Evaluate the transfer library on the same budget, grouped by the original task."""
import argparse
from collections import Counter
from pathlib import Path

from benchmarks.system.lab_report import LEGACY, SEEDS, compare, pack
from ml_system.sealed import read, write


def analyze(panels, legacy):
    old, new = panels["reference"], panels["enabled"]
    if old["implementation"] != new["implementation"] or set(old["panels"]) != set(legacy):
        raise ValueError("Mismatched implementation or coverage")
    before, after = old["panels"], new["panels"]
    if set(before) != set(after):
        raise ValueError("Missing tests")
    changed = {}
    for key, a in before.items():
        b = after[key]
        if (a["control"] != b["control"] or a["attempts"][0] != b["attempts"][0]
                or a["proposals"]["a"] != b["proposals"]["a"] or a["fits"] != b["fits"] or b["fits"] != 16):
            raise ValueError("Control, A or budget changed")
        if a["proposals"]["b"] != b["proposals"]["b"]:
            label = b["proposals"]["b"]
            if b["reference"] == "none" or label not in b["attempts"] or not b["source"]:
                raise ValueError("Missing evidence or training attempt")
            changed[key] = label
    out = {k: v["score"] for k, v in after.items()}
    return dict(vs_default=compare({k: v["score"] for k, v in before.items()}, out, legacy),
                vs_control=compare({k: v["control"] for k, v in before.items()}, out, legacy),
                switches=dict(Counter(changed.values())), changed_tasks=len({legacy[k]["name"] for k in changed}),
                scores_changed=sum(abs(v["score"] - out[k]) > 1e-10 for k, v in before.items()))


def build(root):
    legacy = read(LEGACY)["panels"]
    panels = {}
    for label in ("reference", "enabled"):
        rows = read(root / f"bridge-{label}.json")
        if any((v["branches"], v["retrieval"], v["purpose"], v["transfer"]) !=
               ("both", True, "contest", label == "enabled") for v in rows):
            raise ValueError("Changed experiment settings")
        if len({v["implementation"] for v in rows}) != 1:
            raise ValueError("Mixed versions")
        packed = pack(rows, legacy, SEEDS)
        for row in rows:
            proposal = row["proposals"]["b"]
            packed["panels"][row["key"]].update(reference=proposal["reference"], source=proposal["source"])
        panels[label] = packed
    return dict(scope="Post-hoc transfer development, same public UCI sources.", panels=panels,
                comparisons=analyze(panels, legacy))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    write(args.out, build(args.folder))
