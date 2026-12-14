"""Build the offline study explorer from the two-stage replay."""
import argparse
from pathlib import Path
from statistics import mean, median

from benchmarks.system.deep15_run import PROTOCOL, read, registry, summary
from ml_system.deep_eda.view import compose


def data():
    seal, grades = read("deep15/freeze.json"), read("deep15/grade.json")
    results = summary(seal, grades)
    if results != read("deep15/summary.json") or results["excluded"]:
        raise ValueError("Incomplete panel or stale report")
    tasks = []
    for name, (task, _) in sorted(registry().items()):
        rows = []
        for seed in map(str, PROTOCOL["seeds"]):
            trial = seal[name][seed]
            rows.append(dict(seed=seed, choices=trial["choices"], losses=grades[name][seed]["scores"],
                             rows=trial["layout"]["audit"]["rows"]))
        tasks.append(dict(name=name, task=task, gain=results["gains"][name], rows=rows))
    controls = read("deep15/controls.json")
    tests = []
    for case in sorted({r["case"] for r in controls}):
        rows = [r for r in controls if r["case"] == case]
        tests.append(dict(case=case, n=len(rows), hits=sum(r["adjusted_hit"] for r in rows)
                          if all(r["adjusted_hit"] is not None for r in rows) else None,
                          guarded=sum(bool(r["guarded"]["chosen"]) for r in rows),
                          explore=sum(bool(r["explore"]["chosen"]) for r in rows)))
    arms = []
    for arm in ("screened", "unchecked", "random"):
        gains = [r["gain"][arm] for r in tasks]
        arms.append(dict(name=arm, switches=results["switches"][arm], mean=mean(gains), median=median(gains),
                         higher=sum(x > 0 for x in gains), equal=gains.count(0), lower=sum(x < 0 for x in gains),
                         worst=min(gains)))
    return dict(tasks=tasks, pairs=results["pairs"], controls=tests, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    page = compose(Path(__file__).with_name("deep_eda.html"), data())
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)


if __name__ == "__main__":
    main()
