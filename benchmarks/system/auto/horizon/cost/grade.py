"""Check actual charges, stage eligibility and outer scores in a separate process."""

import argparse
from pathlib import Path
from statistics import fmean
import json
import numpy as np
from sklearn.preprocessing import LabelEncoder
from ml_system.auto import seal
from . import curves, replay


def audit(data, plan):
    rows = data["records"]
    if len(plan["rows"]) != 30 or len(rows) != 30:
        raise ValueError("Missing task")
    bank = cap = 0
    used = dict(rank=0, archive=0)
    for i, (r, p) in enumerate(zip(rows, plan["rows"])):
        prefix = sum(sum(ns[:2]) for ns in r["ns"].values())
        if p["common"] != r["prep"] + prefix:
            raise ValueError("Missing a common charge")
        ordered = replay.rank(replay.prefix(r))
        if i < 15:
            prices = {
                "rank": sum(r["ns"][k][2] for k in ordered[:2]),
                "archive": sum(ns[2] for ns in r["ns"].values()),
            }
            bank += prices["archive"] + p["archive_ns"] - prices["rank"] - p["rank_ns"]
            expected = prices["archive"] + p["archive_ns"]
        else:
            expected = prefix * 8 // 10
            prices = dict(
                archive=expected - p["archive_ns"],
                rank=expected + bank // 15 - p["rank_ns"],
                sunk=expected - p["rank_ns"],
            )
        for method, budget in prices.items():
            action = p[method]
            if action["order"][0] != ordered[0] or (
                (method != "archive" or i < 15) and action["order"] != ordered
            ):
                raise ValueError("Mismatch in leaders")
            if action != replay.purchase(r, action["order"], budget):
                raise ValueError("Unsupported choice")
        if expected != p["cap"]:
            raise ValueError("Bad allowance")
        cap += expected + p["common"]
        for method in used:
            used[method] += p["common"] + p[method + "_ns"] + p[method]["charge"]
    if bank != plan["savings"] or max(used.values()) > cap:
        raise ValueError("Unbalanced feedback cost")
    return dict(cap=cap, savings=bank, used=used)


def grade(raw, folder, decision, receipt):
    plan = seal.load(decision, receipt)
    data = seal.load(folder / "curves.json", plan["curves"])
    if plan["replay"] != seal.sha(replay.__file__) or data["files"] != [
        seal.sha(curves.INPUTS),
        seal.sha(curves.__file__),
    ]:
        raise ValueError("Changed implementation")
    costs = audit(data, plan)
    tasks = json.loads(curves.INPUTS.read_bytes())
    summary = []
    for i, task in enumerate(tasks):
        x, rows = curves.fetch(raw, task)
        y = x.pop(task["target"]).to_numpy()
        methods = ["archive", "rank"] + ([] if i < 5 else ["sunk"])
        scores = []
        for fold in range(3):
            idx = i * 3 + fold
            r, p = data["records"][idx], plan["rows"][idx]
            path = folder / f"{task['task']}-{fold}.npz"
            if (
                r["hash"] != seal.sha(path)
                or r["name"] != task["name"]
                or r["fold"] != fold
            ):
                raise ValueError("Changed prediction file or task")
            fit, _, test = curves.split(rows, fold, y)
            truth = LabelEncoder().fit(y[fit]).transform(y[test])
            with np.load(path, allow_pickle=False) as bundle:
                scores.append(
                    {
                        m: curves.loss(truth, bundle["%s_%s" % tuple(p[m]["choice"])])
                        for m in methods
                    }
                )
        summary.append(
            dict(
                name=task["name"],
                folds=scores,
                mean={m: fmean(r[m] for r in scores) for m in methods},
            )
        )
    return dict(costs=costs, tasks=summary, receipt=receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("raw", "folder", "decision", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    print(seal.save(a.out, grade(a.raw, a.folder, a.decision, a.expect)))
