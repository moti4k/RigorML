"""Join checked aggregate Lab receipts without ever loading row predictions or private answers."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from math import comb, isfinite
import json

from ml_system.sealed import read, write

HERE = Path(__file__).parent
LEGACY = HERE / "lab-legacy.json"
SEEDS = (42, 112, 1121)


def pack(data, old, seeds):
    expected = {key for key, row in old.items() if row["seed"] in seeds}
    if {r["key"] for r in data} != expected or len(data) != len(expected):
        raise ValueError("Incomplete panel")
    packed = {}
    for trial in data:
        if trial.get("failure"):
            raise ValueError("Retain failed panels separately")
        reference = old[trial["key"]]
        if (trial["source"] != reference["csv_sha256"] or trial["folds"] != reference["folds_sha256"]
                or trial["metric"] != reference["metric"] or trial["seed"] != reference["seed"]
                or trial["rows"] != reference["rows"]):
            raise ValueError("Unmatched task, input or folds")
        report = trial["report"]
        if report["failed"] or not all(isfinite(report[k]) for k in ("gain", "control", "score")):
            raise ValueError("Invalid trial")
        operators = list(trial["attempts"].values())
        if sum(x["fit_charge"] for x in operators) != report["fits_charged"]:
            raise ValueError("Inconsistent spend")
        packed[trial["key"]] = dict(control=report["control"], score=report["score"],
            selected=report["selected"], uncertain=report["uncertain"], reason=report["reason"],
            grade=report["predictions"], route=trial["route"], fits=report["fits_charged"],
            attempts=[x["recipe"] or x["script"] for x in operators],
            seconds=round(sum(x["seconds"] for x in operators), 3),
            dev={k: v["pooled"] for k, v in trial["validation"].items() if "+" not in k},
            proposals={k: v["recipe"] for k, v in trial["proposals"].items()})
    return dict(implementation=data[0]["implementation"], panels=packed)


def test_sign(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def compare(base, candidate, legacy):
    if set(base) != set(candidate) or not base:
        raise ValueError("Compare the same panels")
    grouped = defaultdict(list)
    counts = Counter()
    for key in base:
        old = legacy[key]
        diff = (candidate[key]-base[key])*(1 if old["metric"] == "accuracy" else -1)
        if not isfinite(diff):
            raise ValueError("Nonfinite delta")
        grouped[old["name"]].append(diff)
        counts["win" if diff > 1e-10 else "loss" if diff < -1e-10 else "tie"] += 1
    means = {k: fmean(v) for k, v in sorted(grouped.items())}
    wins = [k for k, v in means.items() if v > 1e-10]
    losses = [k for k, v in means.items() if v < -1e-10]
    ties = sorted(set(means)-set(wins)-set(losses))
    return dict(wins=wins, ties=ties, losses=losses, panel_counts=dict(counts),
                sign_test_two_sided=test_sign(len(wins), len(losses)), signed_gains=means)


def compare_all(report, legacy):
    out = {}
    def paired(name, panel, target):
        records = report[panel]["panels"]
        a = {k: target(k, v) for k, v in records.items()}
        b = {k: v["score"] for k, v in records.items()}
        out[name] = compare(a, b, legacy)
    paired("pilot_vs_legacy", "fixed", lambda k, v: legacy[k]["best_dev_score"])
    paired("pilot_vs_codex", "codex", lambda k, v: v["control"])
    paired("current_vs_codex", "final-codex", lambda k, v: v["control"])
    paired("static_vs_auto", "final-static", lambda k, v: report["final-codex"]["panels"][k]["score"])
    paired("current_vs_revised", "final-revision", lambda k, v: v["control"])
    paired("production_vs_codex", "safe-codex", lambda k, v: v["control"])
    paired("production_vs_revised", "safe-revision", lambda k, v: v["control"])
    return out


def build(root):
    legacy = read(LEGACY)["panels"]
    panels = {label: pack(read(root / f"{label}.json"), legacy, (42,) if label.endswith("-revision") else SEEDS)
              for label in ("fixed", "codex", "final-codex", "final-static", "final-revision", "safe-codex", "safe-revision")}
    for k, row in panels["fixed"]["panels"].items():
        if abs(row["control"]-legacy[k]["control"]) > 1e-10:
            raise ValueError("Legacy baseline changed")
        for version in ("final-codex", "final-static", "safe-codex"):
            if abs(panels[version]["panels"][k]["control"]-panels["codex"]["panels"][k]["control"]) > 1e-10:
                raise ValueError("Codex comparison has a different baseline")
    revised = {}
    for row in read(root / "revisions.json"):
        k = row["name"]+"-42"
        if row["folds"] != legacy[k]["folds_sha256"] or row["csv"] != legacy[k]["csv_sha256"]:
            raise ValueError("Revision split changed")
        r = panels["final-revision"]["panels"][k]
        original = panels["codex"]["panels"][k]
        if (r["control"] != row["selected_score"] or original["control"] != row["control"]
                or r["attempts"][0] != row["original" if row["selected"] == "control" else "revision"]):
            raise ValueError("Revision did not reproduce")
        if r["control"] != panels["safe-revision"]["panels"][k]["control"]:
            raise ValueError("Production compared against a different revised program")
        revised[k] = row
    if len(revised) != len(panels["final-revision"]["panels"]):
        raise ValueError("Missing revision")
    return dict(**panels, revisions=revised, comparisons=compare_all(panels, legacy))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = build(args.folder)
    if args.out:
        write(args.out, report)
    print(json.dumps(report["comparisons"], indent=2))
