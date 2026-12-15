"""Project the pinned local LCBench archive onto validation and cost only, or open TEST for grading."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from ml_system.auto import seal
from ml_system.idea_memory import fingerprint

ARCHIVE = "e1e286b8908e079b18951f06536cae11757517b2ff294d73d0f5427b2911ffa7"
EPOCHS = [2, 8, 25, 50]
COUNT = 2000


def project(path, test=False):
    if seal.sha(path) != ARCHIVE:
        raise ValueError("Use the original data_2k_lw.zip from Figshare 11662422 v1")
    with ZipFile(path) as z, z.open("data_2k_lw.json") as f:
        data = json.load(f)
    if len(data) != 35:
        raise ValueError("Wrong task count")
    inputs = {}
    template = None
    for name in sorted(data):
        runs = data.pop(name)
        if set(runs) != {str(i) for i in range(COUNT)}:
            raise ValueError("Incomplete task")
        rows = [runs[str(i)] for i in range(COUNT)]
        cfg = [fingerprint(x["config"]) for x in rows]
        if len(set(cfg)) != COUNT or (template is not None and cfg != template):
            raise ValueError("Configuration IDs are not invariant across tasks")
        template = cfg
        logs = [r["log"] for r in rows]
        if any([v["epoch"][i] for i in EPOCHS] != EPOCHS for v in logs):
            raise ValueError("Epoch mismatch")
        tag = "Train/test_balanced_accuracy" if test else "Train/val_balanced_accuracy"
        scores = np.array([[r[tag][i] for i in EPOCHS] for r in logs], dtype=float)
        if not (
            np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
        ):
            raise ValueError(f"{name} invalid balanced accuracy")
        if test:
            inputs[name] = scores
        else:
            times = np.array(
                [[r["time"][i] for i in (8, 50)] for r in logs], dtype=float
            )
            if not (
                np.isfinite(times).all()
                and (times[:, 0] > 0).all()
                and (times[:, 1] >= times[:, 0]).all()
            ):
                raise ValueError(f"{name} invalid elapsed time")
            inputs[name] = dict(
                scores=scores.tolist(),
                seconds=times.tolist(),
                task=int(rows[0]["results"]["OpenML_task_id"]),
            )
    return inputs if test else dict(configurations=fingerprint(template), tasks=inputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    print(seal.save(a.out, project(a.archive)))
