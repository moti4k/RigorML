"""Recompute paired study summaries from local fold scores. No raw examples or network."""

import json
from pathlib import Path
import numpy as np
from ml_system.auto.seal import load, sha
from .paired_tasks import contrasts
from .tabular_replay.audit import summarize
from .tabular_replay.fetch import PANEL
from .tabular_replay.run import key, RULES
from .amlb_local.audit import panel


def require(ok, label):
    if not ok:
        raise ValueError(f"Panel check failed: {label}")


def check():
    here = Path(__file__).parent
    a = here / "amlb_local"
    report = json.loads((a / "results.json").read_bytes())
    ablation = json.loads((a / "ablation.json").read_bytes())
    require(ablation["source"] == sha(a / "results.json"), "ablation source")
    for mode in ("constant", "increment", "transfer"):
        record = report[mode]
        cases = panel(3 if mode == "transfer" else 10)
        require(len(cases) == (3 if mode == "transfer" else 10), "multiclass cohort")
        rows = record["folds"]
        require(
            set(rows) == {f"{t}/{i}" for t in cases for i in range(10)}, "outer folds"
        )
        for t, name in cases.items():
            f = [rows[f"{t}/{i}"] for i in range(10)]
            for i, r in enumerate(f):
                require(
                    r["seed"] == 5151 + (i if mode != "constant" else 0),
                    "seed schedule",
                )
                require(
                    float(f"{r['loss']['stack']:.6g}") == -r["amlb"],
                    "AMLB sign and rounding",
                )
                require(
                    abs(sum(r["weights"]) - 1) < 1e-10 and min(r["weights"]) >= 0,
                    "weights",
                )
                if mode == "increment":
                    other = report["constant"]["folds"][f"{t}/{i}"]
                    require(
                        r["held"] == other["held"]
                        and (i or r["locked"] == other["locked"]),
                        "shared fold",
                    )
            for rule in ("single", "equal", "stack"):
                require(
                    record["tasks"][name][rule]
                    == np.mean([r["loss"][rule] for r in f]),
                    "fold mean",
                )
            if mode != "constant":
                extra = ablation[mode][name]
                require(len(extra["folds"]) == 10, "ablation coverage")
                for i, r in enumerate(extra["folds"]):
                    require(
                        r["full"] == f[i]["loss"]["stack"]
                        and r["drop_worst"] == r["drop_" + str(r["worst"])],
                        "ablation match",
                    )
                for k, v in extra["means"].items():
                    require(
                        v == np.mean([r[k] for r in extra["folds"]]), "ablation mean"
                    )
        require(
            contrasts(record["tasks"], "stack", maximize=False) == record["contrasts"],
            "log loss contrasts",
        )
    b = here / "tabular_replay"
    table = json.loads((b / "summary.json").read_bytes())
    checks = load(b / "choices.json", table["choices"])
    grades = load(b / "grades.json", table["grades"])
    require(grades["choices"] == table["choices"] and len(PANEL) == 21, "rank panel")
    require(checks["source"]["code"]["panel.json"] == sha(b / "panel.json"), "task IDs")
    keys = {key(c, i) for c in PANEL for i in range(3)}
    require(set(checks["folds"]) == set(grades["folds"]) == keys, "rank folds")
    for k in keys:
        choice = checks["folds"][k]
        require(
            set(choice["weights"]) == set(grades["folds"][k]["auc"]) == set(RULES),
            "rule panel",
        )
        for w in choice["weights"].values():
            require(
                abs(sum(w.values()) - 1) < 1e-8 and min(w.values()) >= 0, "rank weights"
            )
    for k, v in summarize(checks["folds"], grades["folds"]).items():
        require(v == table[k], f"rank {k}")
    size = sum(r["models"] for r in checks["folds"].values())
    require(table["reference"]["measurements"] == 2 * size, "archive checks")
    return dict(
        multiclass_folds=sum(len(v["folds"]) for v in report.values()),
        ablation_folds=130,
        binary_folds=len(keys),
        binary_model_folds=size,
        scope="aggregate replay only",
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
