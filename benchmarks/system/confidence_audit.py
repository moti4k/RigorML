"""C104. Reuse the frozen C102/C103 outcomes. No model deserialization or training."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import confidence, diagnose
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from .feature_report import check

ROOT = Path(__file__).parent
ARTIFACT = ROOT / "confidence-c104.json"
RESULTS = ROOT / "calibration-results.json"


def collect(root):
    data = read(root / "results.json")
    check(data == read(RESULTS))
    jobs = read(root / "design.json")["jobs"]
    check(sha(root / "frozen.json") == data["freeze"])
    check(sha(root / "design.json") == read(root / "frozen.json")["design"])
    records = {}
    for name, row in data["panels"].items():
        folder = root / "runs" / name
        if row["study"] == "c102":
            check(sha(folder / "run/solve-lock.json") == row["run_lock"]["lock"])
            analysis = diagnose.inspect(folder / "run", draws=1000, seed=102, include_confidence=True)
            record = analysis["confidence"]
        else:
            answers = root / "answers" / (name + ".parquet")
            check(sha(answers) == jobs[name]["answers"])
            target = pd.read_parquet(answers)
            check(sha(folder / "official.json") == row["run_lock"]["official"])
            labels = np.asarray(read(folder / "official.json")["labels"])
            values = {}
            for key in ("selected", "unscaled"):
                path = folder / (key + ".parquet")
                check(sha(path) == row["outputs"][key])
                frame = pd.read_parquet(path)
                check(frame.index.equals(target.index))
                check(list(frame.columns) == [*(f"probability_{k}" for k in labels), "decision"])
                values[key] = frame.drop(columns="decision").to_numpy()
            record = confidence.compare(target.label.to_numpy(), labels, values["selected"], values["unscaled"],
                                        "unscaled")
        records[name] = record
    return dict(results=sha(RESULTS), panels=records)


def verify(data):
    panels = read(RESULTS)["panels"]
    check(sha(RESULTS) == data["results"] and data["panels"].keys() == panels.keys())
    for name, item in data["panels"].items():
        row = panels[name]
        count = row["rows"]
        check(item["reference"] == "unscaled" and item["changed_top_class"] == 0)
        check(abs(row["held"]["unscaled"]["gain"]-item["log_loss_gain"]) < 1e-12)
        for k, arm in (("previous", "unscaled"), ("selected", "selected")):
            p = item[k]
            check(abs(p["log_loss"] - row["scores"][arm]) < 1e-12)
            check(p["accuracy"] == row["accuracy"][arm])
            check(sum(b["rows"] for b in p["bins"]) == count)
            for metric, field in (("accuracy", "accuracy"), ("confidence", "mean_confidence")):
                check(abs(sum(b["rows"]*b[metric] for b in p["bins"])/count-p[field]) < 1e-12)
            check(0 <= p["high_confidence_errors"] <= p["high_confidence_rows"] <= count)
            ece = sum(b["rows"]*abs(b["accuracy"]-b["confidence"]) for b in p["bins"])/count
            check(abs(ece - p["ece10"]) < 1e-12)
        strata = item["by_reference_correctness"]
        check(strata["correct"]["rows"] == round(row["accuracy"]["unscaled"]*count))
        check(sum(part["rows"] for part in strata.values()) == count)
        check(abs(sum(p["gain_contribution"] for p in strata.values())-item["log_loss_gain"]) < 1e-12)
    return len(panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", type=Path)
    cli.add_argument("--output", type=Path, default=ARTIFACT)
    args = cli.parse_args()
    if args.collect:
        result = collect(args.collect)
        verify(result)
        freeze(args.output, result)
    print("Verified confidence records", verify(read(args.output)))
