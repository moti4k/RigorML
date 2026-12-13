"""C106. Replay two archived Codex ballots per split. No refitting or new agent calls."""
import json

from ml_system.metric_policy import challenger
from ml_system.task import CLASSIFICATION

from . import calibration_report, stack_report


def replay():
    raw = stack_report.replay()
    calibrated = calibration_report.replay()["c102"]["tasks"]
    tasks = []
    for row in raw["tasks"]:
        if row["study"] not in stack_report.FILES:
            continue
        metric = row["metric"]
        rule = challenger("classification" if metric in CLASSIFICATION else "regression", metric)
        values = row["scores"]
        if rule["strategy"] == "calibrated":
            record = calibrated[row["task"]]
            if abs(values["codex"] - record["codex"]) > 1e-12:
                raise ValueError("Codex comparison changed")
            value = record["selected"]
        else:
            value = values["original"]
        tasks.append(dict(row, strategy=rule["strategy"], scores=dict(routed=value, codex=values["codex"],
                                                                     transfer=values["transfer"])))

    def compare(rows, ref):
        return stack_report.compare(rows, "routed", ref, 106)
    return dict(scope="retrospective option selection", tasks=tasks, splits=sum(t["splits"] for t in tasks),
                overall={k: compare(tasks, k) for k in ("codex", "transfer")},
                by_metric={m: compare([t for t in tasks if t["metric"] == m], "codex")["wtl"]
                           for m in sorted(set(t["metric"] for t in tasks))})


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))

