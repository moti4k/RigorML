"""Verify published decisions and scores, including the second-wave policy that lost."""
import json
from pathlib import Path

import numpy as np

from . import repair_data, repair_transfer, repair_trial
from .repair_first import digest

ROOT = Path(__file__).with_name("repair")
# Sensitivity check only. These groups are approximate, not proof of independent sources.
GROUPS = [
    ["GunPoint", "GunPointAgeSpan", "GunPointMaleVersusFemale", "GunPointOldVersusYoung"],
    ["DistalPhalanxOutlineCorrect", "MiddlePhalanxOutlineCorrect", "ProximalPhalanxOutlineCorrect"],
    ["SonyAIBORobotSurface1", "SonyAIBORobotSurface2"],
    ["openml-12", "openml-14", "openml-16", "openml-18", "openml-22"],
    ["openml-1049", "openml-1063", "openml-1068"],
    ["Computers", "LargeKitchenAppliances", "RefrigerationDevices", "ScreenType", "SmallKitchenAppliances"],
    ["ECG200", "ECGFiveDays", "ECG5000", "TwoLeadECG"],
]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(v, y[k]) for k,v in x.items())
    if isinstance(x, float):
        return abs(x-y) < 1e-12
    return x == y


def wave(folder, tasks):
    first = json.loads((folder/"first.json").read_text())
    plan = json.loads((folder/"choices.json").read_text())
    grades = json.loads((folder/"grades.json").read_text())
    check(digest(folder/"first.json") == plan["first"], "Changed initial evidence")
    check(digest(folder/"choices.json") == grades["lock"], "Changed decisions")
    check(first["code"] == plan["context"]["code"]["repair_first.py"], "Changed control")
    check(all(set(d["tasks"]) == set(tasks) for d in (first,plan,grades)), "Task coverage changed")
    for key, row in grades["tasks"].items():
        locked = plan["tasks"][key]
        fixed = row["fixed_correct"]
        check(row["selected"] == locked["selected"], f"{key} selection drift")
        check(row["kind"] == first["tasks"][key]["input"]["kind"], "Source type changed")
        check(row["final"] == fixed[row["selected"]] and row["linear"] == fixed["linear"], "Wrong score")
        check(all(0 <= n <= row["test"] for n in fixed.values()) and row["test"] > 0, "Invalid correct count")
        check(row["final"]-row["linear"] == row["corrected"]-row["broken"], "Inconsistent mistakes")
        check(0 <= row["broken"] <= row["linear"] and 0 <= row["corrected"] <= row["test"]-row["linear"],
              "Invalid paired count")
    check(same(repair_trial.summary(grades["tasks"]), grades["summary"]), "Unexpected summary")
    return grades


def compare(rows, policy, control):
    def score(row, route):
        name = route[row["kind"]]
        return (row["final"] if name=="adaptive" else row["fixed_correct"][name])/row["test"]
    a = np.array([score(r,policy) for r in rows.values()])
    b = np.array([score(r,control) for r in rows.values()])
    d = a-b
    families = {}
    for key, value in zip(rows,d):
        group = next((g[0] for g in GROUPS if key in g),key)
        families.setdefault(group,[]).append(value)
    cluster_means = np.array([np.mean(v) for v in families.values()])
    draws = np.random.default_rng(42).choice(cluster_means, (10000, len(families))).mean(1)
    return dict(n=len(a), trial=float(a.mean()), control=float(b.mean()), delta=float(d.mean()),
                median=float(np.median(d)), wtl=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())],
                equal_family_delta=float(cluster_means.mean()), approximate_families=len(families),
                resampled_family_range=np.quantile(draws,[.025,.975]).tolist())


def report():
    early = wave(ROOT, repair_data.TASKS)
    late = wave(ROOT/"transfer", repair_transfer.NEW)
    lock = json.loads((ROOT/"transfer"/"policy.json").read_text())
    check(lock["decisions"] == late["lock"] and lock["tasks"] == repair_transfer.NEW, "Policy mismatch")
    check(not (set(early["tasks"]) & set(late["tasks"])), "Reused task id")
    all_rows = {**early["tasks"], **late["tasks"]}
    adaptive = dict(series="adaptive",table="adaptive")
    fixed = dict(series="levels_changes",table="forest")
    reference = dict(series="linear",table="linear")
    return dict(early=early["summary"], late=late["summary"],
                precommitted_transfer=compare(late["tasks"], lock["policy"], lock["rival"]),
                common_rule=compare(all_rows,adaptive,reference),
                vs_fixed_recipes=compare(all_rows,adaptive,fixed),
                by_kind={k:compare({t:r for t,r in all_rows.items() if r["kind"]==k},adaptive,fixed)
                         for k in ("series","table")},
                test_rows=sum(r["test"] for r in all_rows.values()),
                losses=[key for key,v in all_rows.items() if v["final"] < v["linear"]])


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
