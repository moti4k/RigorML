"""Cross-check archived scores and reduce forecasts to paired task summaries."""

from pathlib import Path
import argparse
import numpy as np
from ml_system.auto import ranking, seal
from benchmarks.system.auto.paired_tasks import contrasts
from .run import PANEL, RULES, key, read_fold, read_split, verify


def summarize(choices, grades):
    tasks = {}
    sizes = {r: [] for r in RULES}
    for c in PANEL:
        parts = [key(c, i) for i in range(3)]
        tasks[c["name"]] = {
            r: float(np.mean([grades[k]["auc"][r] for k in parts])) for r in RULES
        }
        for k in parts:
            for r in RULES:
                sizes[r].append(len(choices[k]["weights"][r]))
    other = {c["name"]: tasks[c["name"]] for c in PANEL if not c["lcbench"]}
    return dict(
        tasks=tasks,
        sizes={r: float(np.mean(v)) for r, v in sizes.items()},
        comparisons=contrasts(tasks, "pair", maximize=True),
        outside_lcbench=contrasts(other, "pair", maximize=True),
    )


def published_scores(path):
    import pyarrow.parquet as pq

    columns = [
        "dataset",
        "tid",
        "problem_type",
        "fold",
        "framework",
        "metric",
        "metric_error",
        "metric_error_val",
    ]
    table = pq.read_table(
        path, columns=columns, filters=[("dataset", "in", [r["name"] for r in PANEL])]
    )
    ref = {}
    ids = {c["name"]: c["task"] for c in PANEL}
    for dataset, tid, problem, i, model, metric, error, valid_error in zip(
        *(table[k].to_pylist() for k in columns)
    ):
        group = ref.setdefault((dataset, int(i)), {})
        if (
            ids[dataset] != tid
            or problem != "binary"
            or metric != "roc_auc"
            or model in group
            or not np.isfinite([error, valid_error]).all()
        ):
            raise ValueError(f"Bad score record for {dataset}/{i}/{model}")
        group[model] = (1 - valid_error, 1 - error)
    return ref


def audit(root, choices_sha, grades_sha):
    plan = seal.load(root / "choices.json", choices_sha)
    verify(plan)
    report = seal.load(root / "grades.json", grades_sha)
    if report["choices"] != choices_sha or set(report["folds"]) != set(plan["folds"]):
        raise ValueError("Mismatched choices and grades")
    path = root / "configs.parquet"
    official = published_scores(path)
    errors = []
    for case in PANEL:
        for i, split in enumerate(read_split(root, case)):
            k = key(case, i)
            group = official[(case["name"], i)]
            for j, side in enumerate(("val", "test")):
                y, p, names, hashes = read_fold(root, case, i, side, split)
                row = (plan if j == 0 else report)["folds"][k]
                if row["hashes"] != hashes or set(names) != set(group):
                    raise ValueError(f"{k} changed data or incomplete reference")
                expected = np.array([group[name][j] for name in names])
                errors.append(np.abs(ranking.auc(y, p) - expected))
    d = np.concatenate(errors)
    check = dict(
        configs=seal.sha(path),
        measurements=len(d),
        max_error=float(d.max()),
        within_1e_6=int((d <= 1e-6).sum()),
        within_1e_4=int((d <= 1e-4).sum()),
    )
    result = summarize(plan["folds"], report["folds"])
    return dict(**result, reference=check, choices=choices_sha, grades=grades_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--grades", required=True)
    args = parser.parse_args()
    result = audit(args.root, args.choices, args.grades)
    print(result["reference"])
    print(seal.save(args.root / "summary.json", result))


if __name__ == "__main__":
    main()
