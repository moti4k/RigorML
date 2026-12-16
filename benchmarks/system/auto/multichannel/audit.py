"""Reconstruct scores from prediction files. Publish only counts, costs and hashes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import study as s


SEARCH = {
    "guide_switch": ("plain", "minimal"),
    "moment_switch": ("plain", "moments"),
    "joint": s.ARMS,
}


def series():
    return "2" if "repeat.py" in s.manifest() else ""


def strict_choices(task):
    """Reconstruct the specified strict inequality without changing the historical lock."""
    from ml_system.auto.paired_oof import clears_threshold

    votes = task["votes"]
    picks = {}
    for policy, arms in SEARCH.items():
        eligible = [
            k
            for k in arms[1:]
            if "better" in votes[k]
            and clears_threshold(votes[k]["better"], votes[k]["worse"])
        ]
        picks[policy] = max(
            eligible, key=lambda k: votes[k]["correct"], default="plain"
        )
    return picks


def summarize(data, *, independent=False, exact=False):
    frozen = json.loads((s.ROOT / f"frozen{series()}.json").read_bytes())
    if (
        data["receipt"] != frozen["receipt"]
        or data["manifest"] != frozen["manifest"]
        or s.manifest() != frozen["manifest"]
    ):
        raise ValueError("Wrong provenance")
    if set(data["tasks"]) != set(s.NAMES):
        raise ValueError("Incomplete panel")
    totals = {}
    for policy in (*s.ARMS, *SEARCH):
        accuracy, delta = [], []
        seconds = 0
        changed = failed = 0
        for name in s.NAMES:
            if independent and name == "SelfRegulationSCP2":
                continue
            row = data["tasks"][name]
            task = frozen["tasks"][name]
            choices = strict_choices(task) if exact else task["selected"]
            k = choices.get(policy, policy)
            changed += k != "plain"
            if (
                set(row["runs"]) != set(s.ARMS)
                or type(row["n"]) is not int
                or row["n"] <= 0
            ):
                raise ValueError("Invalid panel entry")
            r = row["runs"][k]
            for field in ("cpu", "inner_cpu"):
                if not math.isfinite(r[field]) or r[field] < 0:
                    raise ValueError("Invalid cost")
            if type(r["correct"]) is not int or not 0 <= r["correct"] <= row["n"]:
                raise ValueError("Invalid correct count")
            if r.get("failure"):
                failed += 1
                if r["correct"] != 0:
                    raise ValueError("Failures score zero")
            elif len(bytes.fromhex(r["digest"])) != 32:
                raise ValueError("Missing prediction digest")
            seconds += r["cpu"] + sum(
                row["runs"][a]["inner_cpu"] for a in SEARCH.get(policy, ())
            )
            accuracy.append(r["correct"] / row["n"])
            delta.append((r["correct"] - row["runs"]["plain"]["correct"]) / row["n"])
        diff = np.array(delta)
        draw = np.random.default_rng(68).choice(diff, (10000, len(diff))).mean(axis=1)
        totals[policy] = dict(
            accuracy=float(np.mean(accuracy)),
            delta=float(diff.mean()),
            interval=np.quantile(draw, [0.025, 0.975]).tolist(),
            worst=float(diff.min()),
            wins=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            losses=int((diff < 0).sum()),
            non_plain=changed,
            failures=failed,
            cpu_s=round(seconds, 5),
        )
    return totals


def labels(record, truth, classes):
    if "failure" in record:
        if "prediction" in record:
            raise ValueError("Conflicting failure")
        return {"correct": 0, "failure": record["failure"]}
    p = record["prediction"]
    if len(p) != len(truth) or not all(type(v) is int and 0 <= v < classes for v in p):
        raise ValueError("Invalid prediction")
    return {
        "correct": int(np.equal(p, truth).sum()),
        "digest": hashlib.sha256(np.array(p, dtype="<i8").tobytes()).hexdigest(),
    }


def build(raw, train, grade):
    plan = json.loads(train.read_bytes())
    test = json.loads(grade.read_bytes())
    frozen = json.loads((s.ROOT / f"frozen{series()}.json").read_bytes())
    if test["receipt"] != s.digest(train) or plan["manifest"] != s.manifest():
        raise ValueError("Result is not bound to this run")
    if any(set(r["tasks"]) != set(s.NAMES) for r in (plan, test)):
        raise ValueError("Missing task")
    rows = {}
    for name in s.NAMES:
        x, v = s.load(raw, name, "TRAIN")
        classes, y = np.unique(v, return_inverse=True)
        _, t = s.load(raw, name, "TEST")
        truth = np.searchsorted(classes, t).tolist()
        task = plan["tasks"][name]
        checks = task["folds"]
        result = test["tasks"][name]
        if truth != result["truth"] or not np.isin(t, classes).all():
            raise ValueError("Test labels changed")
        inner = {k: [] for k in s.ARMS}
        for f, (_, j) in zip(
            checks,
            StratifiedKFold(3, shuffle=True, random_state=68).split(x, y),
            strict=True,
        ):
            if f["indices"] != j.tolist() or f["truth"] != y[j].tolist():
                raise ValueError("Split changed")
            for key in s.ARMS:
                inner[key].append(labels(f["runs"][key], f["truth"], len(classes)))
        selection = dict(shape=list(x.shape), classes=len(classes), **s.decide(checks))
        if selection != frozen["tasks"][name] or selection != {
            k: v for k, v in task.items() if k != "folds"
        }:
            raise ValueError(f"{name} differs from frozen choices")
        records = {}
        for key in s.ARMS:
            r = result["runs"][key]
            records[key] = dict(
                **labels(r, truth, len(classes)),
                cpu=r["cpu_s"],
                inner=inner[key],
                inner_cpu=round(sum(f["runs"][key]["cpu_s"] for f in checks), 5),
            )
        rows[name] = dict(n=len(truth), runs=records)
    return dict(
        manifest=plan["manifest"],
        receipt=frozen["receipt"],
        train_digest=s.digest(train),
        grade_digest=s.digest(grade),
        tasks=rows,
    )


def comparable(result):
    return {
        name: {
            k: {
                field: v
                for field, v in row.items()
                if field not in ("cpu", "inner_cpu")
            }
            for k, row in d["runs"].items()
        }
        for name, d in result["tasks"].items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", nargs=3, type=Path, metavar=("RAW", "TRAIN", "GRADE"))
    p.add_argument("--repeat", action="store_true")
    p.add_argument(
        "--exact", action="store_true", help="Recompute strict policy on integer counts"
    )
    p.add_argument(
        "--independent",
        action="store_true",
        help="Exclude the second SCP task from the follow-up",
    )
    args = p.parse_args()
    if args.repeat:
        from .repeat import configure

        configure()
    elif args.independent:
        p.error("--independent requires --repeat")
    saved = json.loads((s.ROOT / f"results{series()}.json").read_bytes())
    verified = summarize(saved, independent=args.independent, exact=args.exact)
    if args.replay:
        fresh = build(*args.replay)
        summarize(fresh)
        if comparable(saved) != comparable(fresh):
            raise SystemExit("Different predictions")
    print(json.dumps(verified, indent=2))
