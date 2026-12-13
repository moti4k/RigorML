"""Audit branch and retrieval comparisons at fixed budget on the public UCI pilot."""
import argparse
from pathlib import Path

from benchmarks.system.lab_report import LEGACY, SEEDS, compare, pack
from ml_system.sealed import read, write
from ml_system.lab_agents import digest

MODES = {"both": ("both", True), "a": ("a", False), "b": ("b", True), "closed": ("both", False)}


def analyze(groups, legacy, snapshots):
    if set(groups) != set(MODES) or set(snapshots) != {"a", "b"}:
        raise ValueError("Missing versioned comparison")
    # Search-free runs neither load nor hash the catalogue. Pin both file and package manifests.
    without, using = snapshots["a"], snapshots["b"]
    if without != dict(using, catalog=None, notebooks={}) or not using["catalog"] or not using["notebooks"]:
        raise ValueError("Compare all variants of the same version")
    for mode, (_, retrieval) in MODES.items():
        if groups[mode]["implementation"] != digest(using if retrieval else without):
            raise ValueError("Mismatched runtime or catalogue")
    base = groups["both"]["panels"]
    if set(base) != set(legacy):
        raise ValueError("Incomplete panel")
    totals = {}
    for mode, (branches, _) in MODES.items():
        rows = groups[mode]["panels"]
        if set(rows) != set(base):
            raise ValueError("Incomplete comparator")
        for key, row in rows.items():
            first = base[key]
            if (row["fits"] != 16 or row["attempts"][0] != first["attempts"][0]
                    or row["control"] != first["control"]
                    or set(row["proposals"]) != set("ab" if branches == "both" else branches)):
                raise ValueError("Control, allocation or branch mismatch")
            for branch, recipe in row["proposals"].items():
                if recipe not in row["attempts"] or (
                    (mode != "closed" or branch == "a") and recipe != first["proposals"][branch]
                ):
                    raise ValueError("A proposal changed or received no trial")
        reference = {k: v["control" if mode == "both" else "score"] for k, v in rows.items()}
        totals[mode] = dict(
            **compare(reference, {k: v["score"] for k, v in base.items()}, legacy),
            changed_pool=sum(set(base[k]["attempts"]) != set(v["attempts"]) for k, v in rows.items()),
            changed_score=sum(abs(base[k]["score"] - v["score"]) > 1e-10 for k, v in rows.items()),
            fits=sum(v["fits"] for v in rows.values()))
    return totals


def build(root):
    legacy = read(LEGACY)["panels"]
    groups = {}
    for mode, (branches, retrieval) in MODES.items():
        rows = read(root / f"ablate-{mode}.json")
        if any((v["branches"], v["retrieval"], v["purpose"]) != (branches, retrieval, "contest")
               for v in rows) or len({v["implementation"] for v in rows}) != 1:
            raise ValueError("Inconsistent comparison policy")
        groups[mode] = pack(rows, legacy, SEEDS)
    snapshots = {k: read(root / f"runtime-{k}.json") for k in ("a", "b")}
    return dict(scope="Repeated public development tasks. Both branches vs each comparator. Both vs control first.",
                groups=groups, snapshots=snapshots, comparisons=analyze(groups, legacy, snapshots))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    write(args.out, build(args.folder))
