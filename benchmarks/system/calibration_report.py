"""Check paired calibration studies from compact records without downloading text."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml_system.fit_budget import sha
from ml_system.sealed import read

from .calibration_study import EXTERNAL
from .decision_report import outcome
from .feature_report import check

ROOT = Path(__file__).parent


def replay(root=ROOT):
    data = read(root / "calibration-results.json")
    archive = root / "stack-results.json"
    check(sha(archive) == data["sources"]["archive"] and sha(root / "calibration-c103.json") == data["sources"]["inputs"])
    previous = {k: v for k, v in read(archive)["panels"].items()
                if v["study"] in ("c95", "c96") and v["report"]["metric"] == "log_loss"}
    panels = data["panels"]
    check(panels.keys() == set(previous) | set(EXTERNAL))
    results = {}
    for study in ("c102", "c103"):
        records = {k: v for k, v in panels.items() if v["study"] == study}
        check(set(records) == (set(previous) if study == "c102" else set(EXTERNAL)))
        by_task = defaultdict(list)
        counts = defaultdict(Counter)
        for key, row in records.items():
            cal = row["calibration"]
            scores = row["scores"]
            check(row["fits"] == 12 and 1 <= row["units"] <= row["rows"])
            check(row["draws"] == (1000 if row["units"] > 1 else 0))
            check(row["accuracy"]["selected"] == row["accuracy"]["unscaled"])
            check(scores.keys() == row["outputs"].keys() == row["accuracy"].keys())
            check(cal["development_before"] + 1e-12 >= cal["development_after"])
            check(.25 <= cal["rule"].get("temperature", 1.) <= 4 and sum(cal["rule"]["parts"]) == 32)
            if study == "c102":
                old = previous[key]
                check(old["report"]["task"] == row["name"] and old["report"]["held_rows"] == row["rows"])
                check(old["report"]["selected"]["parts"] == cal["rule"]["parts"])
                for role in ("original", "alternative0", "alternative1", "unscaled"):
                    prior = "selected" if role == "unscaled" else role
                    check(old["outputs"][prior] == row["outputs"][role])
                    check(abs(old["report"]["scores"][prior] - scores[role]) < 1e-12)
            else:
                check(row["name"] == key and row["dropped_train"] >= 0)
            refs = ("unscaled", "original", "pooled") + (("codex",) if study == "c102" else ())
            summary = dict(selected=scores["selected"])
            for name in refs:
                held = row["held"][name]
                reference = (scores["alternative0"]+scores["alternative1"])/2 if name == "codex" else scores[name]
                check(reference == held["reference"] and abs(reference-scores["selected"]-held["gain"]) < 1e-12)
                lo, hi = held["interval"]
                if row["units"] == 1:
                    check(lo is None and hi is None)
                    state = "insufficient_units"
                else:
                    check(lo <= hi)
                    state = "positive" if lo > 1e-12 else "negative" if hi < -1e-12 else "unresolved"
                check(state == held["status"])
                counts[name][state] += 1
                summary[name] = reference
            by_task[row["name"]].append(summary)
        means = {k: {r: float(np.mean([x[r] for x in rows])) for r in rows[0]} for k, rows in by_task.items()}
        totals = {}
        for ref in counts:
            signs = [outcome(row[ref]-row["selected"]) for row in means.values()]
            totals[ref] = dict(wtl=[signs.count(i) for i in (1, 0, -1)], panel_intervals=dict(counts[ref]))
        results[study] = dict(tasks=means, comparisons=totals, panels=len(records),
                              cases=sum(r["rows"] for r in records.values()),
                              fits=sum(r["fits"] for r in records.values()),
                              fit_seconds=round(sum(r["fit_seconds"] for r in records.values()), 3))
    return results


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
