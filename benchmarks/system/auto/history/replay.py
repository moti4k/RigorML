"""Verify the stored comparisons and reconstruct fit counts and CPU charges."""

import json
from pathlib import Path
import sys
import math
from collections import Counter

from ml_system.auto.memory import contrast
from ml_system.auto.seal import load, sha
from .recipes import FILES, ORDER, SEEDS, TARGETS, HERE

REPORT = "044227bcafa12e2f508f72c45e5aa182dfc77fec16b79f1241c2350b360a86d1"


def verify(report):
    if (
        report["schema"] != "rigorml.history/1"
        or report["inputs"] != sha(HERE / "data.json")
        or set(report["code"]) != {"recipes.py", "cache.py", "run.py", "PROTOCOL.md"}
        or any(sha(HERE / k) != v for k, v in report["code"].items())
    ):
        raise ValueError("Changed benchmark")
    methods = ["native", *ORDER]
    expected = {f"{k}-{s}" for k in TARGETS for s in SEEDS}
    history = set(FILES) - set(TARGETS)
    if (
        {r["family"] for r in report["history"]} != history
        or len(report["history"]) != len(history)
        or set(report["panels"])
        != {f"{m}-{s}" for s in SEEDS for m in ("local", "global")}
        or set(report["full"]) != expected
        or set(report["costs"]) != expected | {f"{k}-{SEEDS[0]}" for k in history}
    ):
        raise ValueError("Incomplete panel")
    for row in report["costs"].values():
        if set(row) != set(methods) or not all(
            0 <= v["cpu"] < math.inf for v in row.values()
        ):
            raise ValueError("Missing or invalid cost")
    result = dict(
        fits=4 * len(report["costs"]),
        votes=Counter(str(r["vote"]) for r in report["history"]),
        panels={},
    )
    for key, panel in report["panels"].items():
        seed = key.split("-")[1]
        if set(panel["scores"]) != {"uci-" + k for k in TARGETS}:
            raise ValueError("Unexpected families")
        cpu = Counter()
        changes = []
        pairs = []
        more = []
        for family, row in sorted(panel["scores"].items()):
            label = family[4:] + "-" + seed
            full = report["full"][label]
            costs = report["costs"][label]
            if set(full["scores"]) != set(methods):
                raise ValueError("Missing score")
            for arm in ("candidate", "reference"):
                decision = row[arm]
                (second,) = decision["strategies"]
                name = decision["selected"]
                if (
                    second not in ORDER
                    or (arm == "reference" and second != ORDER[0])
                    or name not in ("native", second)
                    or decision["forecast"] != costs[name]["forecast"]
                    or decision["score"] != full["scores"][name]
                ):
                    raise ValueError("Inconsistent two-fit score or forecast")
                cpu[arm] += costs["native"]["cpu"] + costs[second]["cpu"]
            cpu["full"] += sum(v["cpu"] for v in costs.values())
            ref, next_ = row["reference"], row["candidate"]
            if ref["strategies"] != next_["strategies"]:
                changes.append(family)
            pairs.append((ref["score"], next_["score"]))
            more.append((ref["score"], full["scores"][full["selected"]]))
        test = contrast(pairs)
        if test != panel["comparison"] or panel["action"] != (
            "activate" if test["interval"][0] > 0 else "keep"
        ):
            raise ValueError("Decision does not replay")
        result["panels"][key] = dict(
            action=panel["action"],
            changed=changes,
            paired=test,
            four_vs_two=contrast(more),
            cpu_seconds=cpu,
        )
    return result


if __name__ == "__main__":
    path, token = sys.argv[1:] if len(sys.argv) > 1 else (HERE / "report.json", REPORT)
    print(json.dumps(verify(load(Path(path), token)), indent=2, allow_nan=False))
