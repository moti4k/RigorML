"""Rebuild all budget curves from frozen choices and separately measured grades."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from ml_system.fieldwork import audit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/system/loops"
BUDGET = [1, 4, 8, 16]
SEEDS = [173, 421, 877]


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def pair(lock, grades, driver):
    archive = read(grades)
    receipt = read(lock)
    if (archive["seal"] != sha256((DATA / (lock+".json")).read_bytes()).hexdigest() or
            receipt["driver"] != sha256((DATA.parent / driver).read_bytes()).hexdigest() or
            archive["trials"].keys() != receipt["trials"].keys()):
        raise ValueError(f"Unmatched experiments in {grades}")
    return receipt["trials"], archive["trials"]


def summarize(rows, n):
    tasks = sorted({key.rsplit("-", 1)[0] for key in rows})
    if len(tasks) != n or set(rows) != {f"{t}-{s}" for t in tasks for s in SEEDS}:
        raise ValueError("Incomplete panel")
    def aggregate(group):
        return {k: [fmean(col) for col in zip(*(d[k] for d in group), strict=True)]
                for k in group[0]}
    means = {t: aggregate([rows[f"{t}-{s}"] for s in SEEDS]) for t in tasks}
    return dict(tasks=means, macro=aggregate(list(means.values())), seeds=rows)


def tabular():
    locks, grades = pair("sealed", "held", "endurance_trial.py")
    auto = read("automl")
    rows = {}
    code = sha256((ROOT/"ml_system/endurance.py").read_bytes()).hexdigest()
    for key, r in grades.items():
        study = locks[key]
        history = study["history"]
        if study["protocol"]["code"] != code or len(history) != 16:
            raise ValueError("Original search changed")
        row = dict(guarded=[], greedy=[], fixed=[r["scores"][str(i)] for i in range(1, 7)],
                   flaml=[auto[key]["balanced_accuracy"]])
        for n in BUDGET:
            choices = dict(guarded=history[n-1]["selected"],
                           greedy=1+max(range(n), key=lambda j: history[j]["score"]))
            if choices != r["choices"][str(n)]:
                raise ValueError("Selection mismatch")
            for name, pick in choices.items():
                row[name].append(r["scores"][str(pick)])
        rows[key] = row
    return summarize(rows, 4)


def series():
    locks, grades = pair("waveform-lock", "waveform-held", "waveform_trial.py")
    rows = {}
    for key, r in grades.items():
        row = {}
        for subset in ["all", "distinct"]:
            row["base_"+subset] = [r["scores"]["0"][subset]]
            for field in ("candidate", "selected"):
                row[field+"_"+subset] = []
                for n, c in zip(BUDGET, locks[key]["choices"], strict=True):
                    if (c["budget"] != n or not 1 <= c["candidate"] <= n or
                            c["selected"] != (c["candidate"] if c["comparison"]["passes"] else 0)):
                        raise ValueError("Inconsistent specialist comparison")
                    row[field+"_"+subset].append(r["scores"][str(c[field])][subset])
        rows[key] = row
    return summarize(rows, 5)


def build():
    trace, registry = read("trace"), read("registry")
    if len(registry) != 4:
        raise ValueError("Incomplete evolution replay")
    for step, event in zip(trace, registry, strict=True):
        if (event["level"] != step["level"] or step["changes"]["pairs"] != len(event["pairs"]) or
                step["changes"]["score"] != sum(r["old"] != r["new"] for r in event["pairs"]) or
                event["action"] != step["action"] or not step["replay"]):
            raise ValueError("Inconsistent policy trace")
    return dict(tabular=tabular(), series=series(), budgets=BUDGET, seeds=SEEDS, trace=trace,
                routing=read("routing-results"), queue=read("queue"), venues=read("venues"),
                reading=audit(DATA / "reading", "76caad624ec273e6f3da5badc91bd59920b56df3b9b44799d824886849cb0a58"))


def render():
    data = json.dumps(build(), allow_nan=False, sort_keys=True).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("__RESULTS__", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?")
    args = p.parse_args()
    if args.out:
        args.out.write_text(render(), encoding="utf-8")
    else:
        results = build()
        print(json.dumps({k:results[k]["macro"] for k in ("tabular", "series")}, indent=2))
