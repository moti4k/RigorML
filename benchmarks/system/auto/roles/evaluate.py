"""One panel per invocation. Separate the evaluator from the disposable guest."""

import argparse
import hashlib
import json
from pathlib import Path

from runner import run
from tasks import inputs, score


def evaluate(file, expected, stage, output):
    source = file.read_bytes()
    if not expected or hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("Source changed before execution")
    with output.open("x") as out:
        report = {"source": expected, "stage": stage}
        for key in ("A", "B"):
            r = run(key, inputs(key, stage), source.decode())
            if "prediction" in r:
                pred = r.pop("prediction")
                try:
                    r["score"] = score(key, pred, stage)
                    if stage == "audit":
                        r["values"] = pred
                except (TypeError, ValueError, OverflowError):
                    r["failure"] = "invalid"
            report[key] = r
        json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("expected")
    cli.add_argument("stage", choices=("check", "audit"))
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    evaluate(a.file, a.expected, a.stage, a.output)
