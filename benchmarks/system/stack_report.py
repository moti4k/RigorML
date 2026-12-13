"""Rebuild paired task results from archived forecasts' scores and old menu ballots."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml_system.fit_budget import sha
from ml_system.sealed import read

from .decision_report import outcome
from .feature_report import check, replay_decision

ROOT = Path(__file__).parent
FILES = ("c95", "c96")


def compare(rows, candidate, reference, seed):
    """Average within task first, then resample whole data sources."""
    grouped = defaultdict(list)
    by_family = defaultdict(list)
    for row in rows:
        scores = row["scores"]
        sign = outcome((scores[candidate]-scores[reference]) * (1 if row["higher"] else -1))
        grouped[row["source"]].append(sign)
        by_family[row["family"]].append(sign)
    groups = sorted(grouped)
    num = np.asarray([sum(grouped[k]) for k in groups])
    den = np.asarray([len(grouped[k]) for k in groups])
    take = np.random.default_rng(seed).integers(len(groups), size=(10_000, len(groups)))
    bounds = np.quantile(num[take].sum(1)/den[take].sum(1), [.025, .975]).tolist()

    def count(signs):
        return [signs.count(i) for i in (1, 0, -1)]

    return dict(wtl=count(sum(grouped.values(), [])), sources=len(groups), interval=bounds,
                by_family={k: count(v) for k, v in by_family.items()})


def validate_stack(report):
    stack = report["stack"]
    seq = stack["sequence"]
    names = report["recipes"]
    check(len(seq) == 32 and all(type(i) is int and 0 <= i < len(names) for i in seq))
    counts = [seq.count(i) for i in range(len(names))]
    check(stack["models"] == names and stack["rule"] == report["selected"] and stack["rule"]["parts"] == counts)
    check(report["active_models"] == [n for n, c in zip(names, counts, strict=True) if c])
    check(np.isfinite(list(report["scores"].values())).all())
    if report["metric"] == "f1":
        check(stack["rule"]["threshold"] in (.5, .35, .65, .2))
    if report["metric"] in ("rmsle", "log_rmse"):
        check(stack["rule"]["log_space"] is True)


def replay(root=ROOT):
    data = read(root / "stack-results.json")
    panels = data["panels"]
    for name, checksum in data["sources"]["study"].items():
        if name.endswith(".json"):
            check(sha(root / name) == checksum)
    expected = {s: read(root / f"decision-{s}-results.json")["panels"] for s in FILES}
    votes = {s: read(root / f"decision-{s}-votes.json") for s in FILES}
    specs = {c["name"]: c for study in FILES for c in read(root / f"decision-{study}.json")["cases"]}
    spec = read(root / "stack-c101.json")
    groups = defaultdict(list)
    seconds, totals = Counter(), Counter()
    for study in [*FILES, "c101"]:
        check({k for k, row in panels.items() if row["study"] == study}
              == set(spec["cases"] if study == "c101" else expected[study]))
    for key, row in panels.items():
        report, study = row["report"], row["study"]
        check(report["scores"].keys() == row["outputs"].keys() == row["choices"].keys())
        validate_stack(report)
        scores, name = report["scores"].copy(), report["task"]
        if study == "c101":
            check(report["strategy"] == "feature-stack" and report["fits"] == 24)
            check(report["metric"] == spec["cases"][name]["metric"] and key == name)
            replay_decision(dict(report, recipes=report["feature_search"]["replacement_models"]))
            check(abs(row["comparisons"]["raw_stack_vs_original"]["gain"] -
                      (scores["raw_stack"]-scores["original"])*(1 if report["higher"] else -1)) <= 1e-12)
        else:
            check(report["strategy"] == "stack" and report["fits"] == 12)
            prior = expected[study][key]
            check(all(prior[k] == report[k] for k in ("task", "metric", "higher", "held_rows", "split", "units")))
            check(len(votes[study][key]) == 2)
            for i, vote in enumerate(votes[study][key]):
                role = f"alternative{i}"
                check(row["choices"][role] == vote["index"])
                check(row["outputs"][role] == prior["outputs"][role])
            for role in ("alternative0", "alternative1", "incumbent", "pooled", "selected"):
                ref = role if role != "selected" else ("transfer" if study == "c95" else "original")
                check(abs(prior["scores"][role]-scores[ref]) <= 1e-10)
            scores["codex"] = (scores.pop("alternative0")+scores.pop("alternative1")) / 2
            check(scores["codex"] == row["comparisons"]["mean_alternative_score"]["reference"])
        seconds[study] += sum(row["fit_seconds"].values())
        totals[study] += report["fits"]
        groups[study, name].append((report, row["family"], scores))

    tasks = []
    for (study, name), entries in groups.items():
        first, family, scores = entries[0]
        source = name if study == "c101" else specs[name]["source"]
        tasks.append(dict(study=study, task=name, family=family, metric=first["metric"], higher=first["higher"],
                          source=source, splits=len(entries),
                          scores={k: float(np.mean([v[k] for _, _, v in entries])) for k in scores}))

    def historical(rows):
        return {k: compare(rows, "selected", k, 100) for k in ("codex", "original", "pooled", "transfer")}

    prior = [row for row in tasks if row["study"] in FILES]
    fresh = [row for row in tasks if row["study"] == "c101"]
    comparisons = dict(c100=historical(prior))
    comparisons.update({s: historical([r for r in prior if r["study"] == s]) for s in FILES})
    comparisons["c101"] = {k: compare(fresh, "selected", k, 101) for k in ("replacement", "raw_stack", "original")}
    comparisons["c101"]["raw_stack_vs_original"] = compare(fresh, "raw_stack", "original", 101)
    return dict(comparisons=comparisons, fits=dict(totals), fit_seconds={k: round(v, 3) for k, v in seconds.items()},
                panels=len(panels), tasks=tasks)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
